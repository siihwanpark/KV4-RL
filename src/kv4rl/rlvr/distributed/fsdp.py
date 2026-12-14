"""FSDP2 wrap, OOM recovery, grad clipping, state-dict and offload helpers (after verl ``utils/fsdp_utils.py``)."""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard


def apply_fsdp2(model: nn.Module, mesh: DeviceMesh) -> nn.Module:
    """``fully_shard`` the wrap targets deepest-first (a nested unit must be sharded before its parent),
    then the root. The fp32 sharded parameter is the master copy; compute runs in bf16."""
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True,
    )
    fsdp_kwargs = dict(mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
    depth = {id(m): name.count(".") for name, m in model.named_modules()}
    targets = sorted(_wrap_targets(model), key=lambda m: depth[id(m)], reverse=True)
    for mod in targets:
        fully_shard(mod, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)   # root: fsdp2 keeps it unsharded after forward
    return model


def _wrap_targets(model: nn.Module) -> list[nn.Module]:
    """Decoder layers (by ``_no_split_modules`` class name) plus untied ``embed_tokens``/``lm_head``."""
    layer_cls = set(getattr(model, "_no_split_modules", None)
                    or getattr(getattr(model, "config", None), "_no_split_modules", []) or [])
    tie = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
    # Tied embed/lm_head share one weight, so they cannot be separate units; they stay in the root.
    wrap_by_name = set() if tie else {"embed_tokens", "lm_head"}
    out = []
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if mod.__class__.__name__ in layer_cls or (leaf in wrap_by_name and hasattr(mod, "weight")):
            out.append(mod)
    return out


@torch.no_grad()
def reset_fsdp2_after_oom(model: nn.Module) -> None:
    """Force every FSDP2 unit back to SHARDED + IDLE after a caught CUDA OOM skipped the reshard hooks.
    Collective-free: the discarded gradient needs no reduce-scatter, so ranks cannot desync."""
    if not isinstance(model, FSDPModule):
        return
    torch.cuda.synchronize()   # drain the orphaned all-gather/reduce before dropping their buffer refs
    root_state = model._get_fsdp_state()
    idle = type(root_state._training_state).IDLE
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        state = module._get_fsdp_state()
        state._training_state = idle
        pg = state._fsdp_param_group
        if pg is None:
            continue
        pg._all_gather_result = None
        pg._to_sharded()
        for fsdp_param in pg.fsdp_params:
            if hasattr(fsdp_param, "_unsharded_param") and fsdp_param._unsharded_param.grad is not None:
                fsdp_param._unsharded_param.grad = None
        pg._post_reduce_event = None
        pg._all_reduce_state = None
        pg._partial_reduce_output = None
        pg._training_state = idle
        pg._post_forward_indices.clear()
    comm = root_state._comm_ctx
    comm.all_gather_state = None
    comm.reduce_scatter_state = None
    comm.post_forward_order.clear()
    state_ctx = root_state._state_ctx
    state_ctx.iter_forward_root = None
    state_ctx.post_backward_final_callback_queued = False


def fsdp2_clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """Global-norm clip over DTensor grads, which ``clip_grad_norm_`` cannot take directly."""
    from torch.nn.utils.clip_grad import _clip_grads_with_norm_, _get_total_norm
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    else:
        parameters = list(parameters)
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = _get_total_norm(grads, norm_type, error_if_nonfinite, foreach)
    total_norm = total_norm.to(torch.cuda.current_device(), non_blocking=True)
    _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach)
    return total_norm


@torch.no_grad()
def fsdp2_full_state_dict(model: nn.Module) -> dict:
    """Gather a full fp32 state dict on rank 0 (CPU-offloaded); other ranks get ``{}``."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    sd = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )
    return sd if dist.get_rank() == 0 else {}


@torch.no_grad()
def fsdp2_load_full_state_dict(model: nn.Module, full_state: dict, *, mesh: DeviceMesh) -> None:
    """Load a rank-0 full state dict into the sharded model by broadcast."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    dev = torch.cuda.current_device()
    if dist.get_rank() == 0:
        model.to(device=dev, non_blocking=True)
    else:
        model.to_empty(device=dev)
    set_model_state_dict(
        model, full_state,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )
    # rotary_emb and other buffers are not in state_dict; broadcast them from rank0.
    for buf in model.buffers():
        dist.broadcast(buf, src=0)


@torch.no_grad()
def offload_fsdp_model_to_cpu(model: nn.Module, empty_cache: bool = True) -> None:
    """``model.cpu()`` moves this rank's DTensor shards in place."""
    model.cpu()
    if empty_cache:
        torch.cuda.empty_cache()


@torch.no_grad()
def load_fsdp_model_to_gpu(model: nn.Module) -> None:
    model.to(torch.cuda.current_device())


@torch.no_grad()
def offload_fsdp_optimizer(optimizer: torch.optim.Optimizer) -> None:
    if not optimizer.state:
        return
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to("cpu", non_blocking=True)


@torch.no_grad()
def load_fsdp_optimizer(optimizer: torch.optim.Optimizer, device) -> None:
    if not optimizer.state:
        return
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device, non_blocking=True)
