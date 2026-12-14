"""Guard-free dynamic-shape torch.compile of the forward, split at the attention ops."""
from __future__ import annotations

import operator
from typing import Any, Callable

import torch
import torch.fx as fx
from torch import Tensor
from torch._dispatch.python import enable_python_dispatcher

# Forward args whose leading dim is the flat [nnz] token axis.
TOKEN_DIM_ARGS = ("input_ids", "position_ids")

# Every engine arms a fresh single-use backend, which misses the BACKEND_MATCH guard Dynamo always
# keeps, so each engine build spends one cache entry; under fullgraph=True the limit raises.
DYNAMO_RECOMPILE_LIMIT = 512


def raise_recompile_limit() -> None:
    """Let one process arm as many engines as a training run needs. Idempotent; never lowers."""
    config = torch._dynamo.config
    config.recompile_limit = max(config.recompile_limit, DYNAMO_RECOMPILE_LIMIT)
    config.cache_size_limit = max(config.cache_size_limit, DYNAMO_RECOMPILE_LIMIT)
    config.accumulated_recompile_limit = max(config.accumulated_recompile_limit,
                                             4 * DYNAMO_RECOMPILE_LIMIT)


def guard_free_compile_kwargs() -> dict[str, Any]:
    """``torch.compile`` kwargs for one guard-free artifact whose only symbolic dim is the token dim.

    A fresh dict per call: ``torch.compile`` pops ``guard_filter_fn`` out of ``options`` in place.
    """
    return {
        "fullgraph": True,
        "dynamic": False,
        "options": {"guard_filter_fn": lambda guards: [False for _ in guards]},
    }


class CompiledForward:
    """A bound forward compiled once, guard-free, with the token dim marked dynamic on first call."""

    def __init__(self, forward: Callable[..., Tensor], backend: Any):
        self._forward = forward
        self._marked = False
        self._compiled_callable = torch.compile(forward, backend=backend, **guard_free_compile_kwargs())

    def __call__(self, **kwargs: Any) -> Tensor:
        if not self._marked:
            for name in TOKEN_DIM_ARGS:
                arg = kwargs.get(name)
                if isinstance(arg, Tensor):
                    torch._dynamo.mark_dynamic(arg, [0])
            self._marked = True
        return self._compiled_callable(**kwargs)


# Must match the op names registered in attention.py byte for byte, or the graph never splits.
SPLITTING_OPS: list[str] = [
    "kv4rl::unified_attention_with_output",
    "kv4rl::unified_kv_cache_update",
]

# Auto-functionalization V2 may reorder the in-place residual/norm ops, so it stays off.
_GLUE_INDUCTOR_CONFIG: dict[str, Any] = {
    "enable_auto_functionalized_v2": False,
    "combo_kernels": True,
    "benchmark_combo_kernel": True,
}


class AttentionSplitBackend:
    """torch.compile backend: attention submodules stay eager, the glue between them is compiled.

    Splitting makes each layer's norm an isomorphic island, so Inductor reuses one norm kernel."""

    def __init__(self) -> None:
        self._called = False

    def __call__(self, gm: fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
        assert not self._called, "AttentionSplitBackend can only be called once"
        self._called = True
        split_gm = split_at_attention(gm)
        # Drive the glue compile by the outer graph's fake placeholders so the token dim stays symbolic.
        fake_args = _fake_placeholder_args(gm, example_inputs)
        _compile_glue_submodules_inplace(split_gm, fake_args)
        # Unwrapping the output desyncs Dynamo's output spec and collapses [nnz, hidden] to [hidden].
        return split_gm


def split_at_attention(gm: fx.GraphModule) -> fx.GraphModule:
    """Isolate every attention-op node into its own submodule and split the glue around it.

    Raises if no split point was hit rather than silently returning one monolithic graph."""
    subgraph_id = 0
    node_to_subgraph_id: dict[fx.Node, int] = {}
    for node in gm.graph.nodes:
        if node.op in ("output", "placeholder"):
            continue
        # getitem rides with its producer so no tuple crosses a split.
        if node.op == "call_function" and node.target == operator.getitem:
            input_node = node.args[0]
            if input_node.op != "placeholder":
                node_to_subgraph_id[node] = node_to_subgraph_id[input_node]
                continue
        if _should_split(node, SPLITTING_OPS):
            subgraph_id += 1
            node_to_subgraph_id[node] = subgraph_id
            # Keep consecutive splitting ops together.
            if _should_split(node.next, SPLITTING_OPS):
                subgraph_id -= 1
            else:
                subgraph_id += 1
        else:
            node_to_subgraph_id[node] = subgraph_id
    # keep_original_order=True preserves the layer-to-layer in-place KV write ordering.
    split_gm = torch.fx.passes.split_module.split_module(
        gm, None, lambda n: node_to_subgraph_id[n], keep_original_order=True
    )
    n_submods = sum(1 for name, _ in split_gm.named_children() if name.startswith("submod_"))
    if n_submods <= 1:
        raise RuntimeError(
            f"split_at_attention produced {n_submods} submodule(s): no attention split point hit. "
            f"Check SPLITTING_OPS matches the registered op names {SPLITTING_OPS} "
            f"(attention.py kv4rl_lib.define)."
        )
    return split_gm


def _should_split(node: fx.Node, splitting_ops: list[str]) -> bool:
    if node.op != "call_function":
        return False
    target = node.target
    if isinstance(target, torch._ops.OpOverloadPacket):
        return target._qualified_op_name in splitting_ops
    if isinstance(target, torch._ops.OpOverload):
        packet_name = target.name()
        overload_name = f"{packet_name}.{target._overloadname}"
        return overload_name in splitting_ops or packet_name in splitting_ops
    return False


def _fake_placeholder_args(gm: fx.GraphModule, example_inputs: list[Any]) -> list[Any]:
    """The outer graph's placeholder FakeTensors, which carry the SymInt token dim from mark_dynamic."""
    fake_values = [n.meta["example_value"] for n in gm.graph.find_nodes(op="placeholder")]
    return [
        fake_values[i] if isinstance(t, torch.Tensor) else t
        for i, t in enumerate(example_inputs)
    ]


def _compile_glue_submodules_inplace(split_gm: fx.GraphModule, fake_args: list[Any]) -> None:
    """Replace each glue submodule with a dynamic-shape Inductor compile; attention stays eager."""
    _GlueCompileInterpreter(split_gm).run(*fake_args)


class _GlueCompileInterpreter(fx.Interpreter):
    """Fake-runs the split graph and swaps each glue submodule for a lazily compiled wrapper.

    No submodule executes on fakes: Inductor opens its own FakeTensorMode, so compile is deferred."""

    def __init__(self, split_gm: fx.GraphModule) -> None:
        super().__init__(split_gm)
        from torch._guards import detect_fake_mode

        self._fake_mode = detect_fake_mode()

    def run(self, *args: Any) -> Any:
        fake_args = [
            self._fake_mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args
        ]
        with self._fake_mode, enable_python_dispatcher():
            return super().run(*fake_args)

    def call_module(self, target, args, kwargs):
        submod = self.fetch_attr(target)
        out_nodes = submod.graph.output_node().args[0]
        output = fx.map_arg(out_nodes, lambda node: node.meta["example_value"])
        if (
            isinstance(target, str)
            and target.startswith("submod_")
            and not _is_attention_submod(submod)
        ):
            # Placeholder example values carry the SymInt token dim, so one artifact serves every
            # width and nnz=1 does not specialize.
            fake_inputs = [n.meta["example_value"] for n in submod.graph.find_nodes(op="placeholder")]
            from torch._inductor.compile_fx import graph_returns_tuple

            self.module.__dict__[target] = _LazyGlueSubmod(
                submod, fake_inputs, graph_returns_tuple(submod), _GLUE_INDUCTOR_CONFIG
            )
        return output


class _LazyGlueSubmod:
    """One glue submodule, standalone-compiled with a symbolic token dim at the first real forward.

    Deferred because compiling inside the split-time fake run raises 'Mixing fake modes NYI'."""

    def __init__(self, submod: fx.GraphModule, fake_inputs: list[Any], returns_tuple: bool,
                 config: dict[str, Any]) -> None:
        self._submod = submod
        self._fake_inputs = fake_inputs
        self._returns_tuple = returns_tuple
        self._config = config
        self._artifact: Callable[..., Any] | None = None

    def __call__(self, *args: Any) -> Any:
        if self._artifact is None:
            from torch._inductor import standalone_compile

            self._artifact = standalone_compile(
                self._submod, self._fake_inputs, dynamic_shapes="from_graph",
                options={"config_patches": self._config},
            )
        out = self._artifact(*args)
        # Inductor keeps the graph's tuple output where the eager submod returns a bare Tensor.
        if not self._returns_tuple and isinstance(out, (tuple, list)):
            return out[0]
        return out


def _is_attention_submod(submod: fx.GraphModule) -> bool:
    return any(_should_split(node, SPLITTING_OPS) for node in submod.graph.nodes)
