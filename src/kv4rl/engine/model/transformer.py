"""Paged-KV inference transformer with owned, TP-local weights for an HF causal LM."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kv4rl.quant.rollout import DEFAULT_ROT_BLOCK, in_scale_for

from ..quant_plan import UNQUANTIZED, RolloutQuantPlan
from ..runtime import attention  # noqa: F401 — registers kv4rl::unified_* attention ops
from .compile import CompiledForward
from .functional import (
    add_rmsnorm_native,
    build_rope_cos_sin_cache,
    qk_norm_native,
    rmsnorm_native,
    rope_native,
    silu_and_mul_native,
)
from .gemm import DerivedWeights, Rotation, quantized_linear


class _LocalMLP:
    """TP-local gate/up/down Linears under the HF MLP attribute names :class:`FusedSwiGLUMLP` reads."""

    def __init__(self, gate_proj: nn.Linear, up_proj: nn.Linear, down_proj: nn.Linear):
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj


class _OwnedNorm(nn.Module):
    """RMSNorm holder exposing ``.weight`` and ``.variance_epsilon``, filled before the first forward."""

    def __init__(self, weight_shape, eps: float, device, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(weight_shape, device=device, dtype=dtype), requires_grad=False)
        self.variance_epsilon = eps


class FusedSwiGLUMLP(nn.Module):
    """SwiGLU MLP: fused ``[gate;up]`` matmul + ``silu_and_mul`` + ``down_proj``."""

    def __init__(self, hf_mlp: nn.Module, tp_ctx: Any | None = None,
                 quant: RolloutQuantPlan = UNQUANTIZED,
                 gate_up_in_scale: Tensor | None = None, down_in_scale: Tensor | None = None,
                 rotation: Rotation = Rotation(), quant_device: torch.device | None = None):
        super().__init__()
        gate = hf_mlp.gate_proj
        up = hf_mlp.up_proj
        self._hf_gate = gate
        self._hf_up = up
        self.down_proj = hf_mlp.down_proj
        self.tp_ctx = tp_ctx                              # None on tp=1 → all_reduce is a no-op
        self._fused_gate_up_weight: Tensor | None = None
        self.refresh_fused_weight()
        # Quantized copies the GEMM reads; None on the bf16 path.
        self.derived_gate_up: DerivedWeights | None = None
        self.derived_down: DerivedWeights | None = None
        if quant.weight_quant is not None:
            self.derived_gate_up = DerivedWeights(quant.weight_quant.fmt,
                                                  self._fused_gate_up_weight, gate_up_in_scale,
                                                  quant.max_rows, rotation, device=quant_device)
            self.derived_down = DerivedWeights(quant.weight_quant.fmt, self.down_proj.weight,
                                               down_in_scale, quant.max_rows, rotation, device=quant_device)

    def refresh_fused_weight(self) -> None:
        """Rebuild the fused gate+up concat in place so captured CUDA-graph pointers stay valid."""
        weights = [self._hf_gate.weight, self._hf_up.weight]
        with torch.no_grad():
            if self._fused_gate_up_weight is None:
                self._fused_gate_up_weight = torch.cat(weights, dim=0)
            elif weights[0].untyped_storage().data_ptr() == self._fused_gate_up_weight.untyped_storage().data_ptr():
                return  # gate/up already alias the fused buffer; cat would self-alias
            else:
                torch.cat(weights, dim=0, out=self._fused_gate_up_weight)

    def refresh_derived(self) -> None:
        """Re-derive the quantized copies from the current weights; must run wherever
        ``refresh_fused_weight`` does, since the GEMM reads only the derived copy."""
        if self.derived_gate_up is None:
            return
        self.derived_gate_up.refresh(self._fused_gate_up_weight)
        self.derived_down.refresh(self.down_proj.weight)

    def forward(self, x: Tensor) -> Tensor:
        # Under TP the row-sharded down_proj yields a partial sum per rank; all_reduce completes it.
        if self.derived_gate_up is not None:
            gate_up = quantized_linear(x, self.derived_gate_up)
        else:
            gate_up = F.linear(x, self._fused_gate_up_weight)           # [N, 2H/tp]
        h = silu_and_mul_native(gate_up)                               # [N, H/tp]
        if self.derived_down is not None:
            out = quantized_linear(h, self.derived_down)
        else:
            out = self.down_proj(h)
        return self.tp_ctx.all_reduce(out) if self.tp_ctx is not None else out


class Attention(nn.Module):
    """Paged-KV attention: fused qkv → optional per-head q/k norm → RoPE → KV-cache update + attention
    ops → o_proj. The ops find this module's KV slices through ForwardContext by ``layer_name``."""

    def __init__(
        self,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_proj: nn.Module,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        q_norm: nn.Module | None = None,
        k_norm: nn.Module | None = None,
        tp_ctx: Any | None = None,
        quant: RolloutQuantPlan = UNQUANTIZED,
        qkv_in_scale: Tensor | None = None,
        o_in_scale: Tensor | None = None,
        rotation: Rotation = Rotation(),
        quant_device: torch.device | None = None,
    ):
        super().__init__()
        # Read by kv4rl::unified_kv_cache_update, the one write hook for prefill and decode alike.
        self.kv_quant = quant.kv_quant
        self.q_proj = q_proj            # local column shard under TP
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj            # local row shard under TP
        # None when the model has no q/k norm.
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.tp_ctx = tp_ctx            # None on tp=1 → all_reduce is a no-op
        # Head counts are rank-local under TP.
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.q_dim = num_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self._rope_cos_sin_cache: Tensor | None = None     # set by Transformer.from_hf

        # Both bound by Transformer.from_hf (layer_name is the ForwardContext lookup key).
        self.layer_name: str = ""
        self.kv_cache_layer: Tensor | None = None
        # This layer's slice of the packed KV pools; None when KV is unpacked, which the ops dispatch on.
        self.kv_codes_layer: Tensor | None = None
        self.kv_meta_layer: Tensor | None = None
        # This layer's high-precision band slice and its scale.
        self.kv_side_layer: Tensor | None = None
        self.kv_side_scale_layer: Tensor | None = None

        self._fused_qkv_weight: Tensor | None = None
        self.refresh_fused_qkv_weight()
        # Quantized copies the GEMM reads; None on the bf16 path.
        self.derived_qkv: DerivedWeights | None = None
        self.derived_o: DerivedWeights | None = None
        if quant.weight_quant is not None:
            self.derived_qkv = DerivedWeights(quant.weight_quant.fmt, self._fused_qkv_weight,
                                              qkv_in_scale, quant.max_rows, rotation, device=quant_device)
            self.derived_o = DerivedWeights(quant.weight_quant.fmt, self.o_proj.weight, o_in_scale,
                                            quant.max_rows, rotation, device=quant_device)

    def refresh_fused_qkv_weight(self) -> None:
        """Rebuild the fused q/k/v concat in place so captured CUDA-graph pointers stay valid."""
        weights = [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight]
        with torch.no_grad():
            if self._fused_qkv_weight is None:
                self._fused_qkv_weight = torch.cat(weights, dim=0)
            elif weights[0].untyped_storage().data_ptr() == self._fused_qkv_weight.untyped_storage().data_ptr():
                return  # q/k/v already alias the fused buffer; cat would self-alias
            else:
                torch.cat(weights, dim=0, out=self._fused_qkv_weight)

    def refresh_derived(self) -> None:
        """Re-derive the quantized copies; must run wherever ``refresh_fused_qkv_weight`` does."""
        if self.derived_qkv is None:
            return
        self.derived_qkv.refresh(self._fused_qkv_weight)
        self.derived_o.refresh(self.o_proj.weight)

    def forward(
        self,
        hidden_states: Tensor,                  # [nnz, hidden_size]
        position_ids: Tensor,                   # [nnz] int64
    ) -> Tensor:                                 # [nnz, hidden_size]
        nnz = hidden_states.shape[0]
        qkv = (quantized_linear(hidden_states, self.derived_qkv)
               if self.derived_qkv is not None
               else F.linear(hidden_states, self._fused_qkv_weight))
        q_flat = qkv[:, : self.q_dim]
        k_flat = qkv[:, self.q_dim : self.q_dim + self.kv_dim]
        v_flat = qkv[:, self.q_dim + self.kv_dim :]
        if self.q_norm is not None:
            q_flat = qk_norm_native(
                q_flat, self.q_norm.weight, self.q_norm.variance_epsilon, self.num_heads, self.head_dim)
            k_flat = qk_norm_native(
                k_flat, self.k_norm.weight, self.k_norm.variance_epsilon, self.num_kv_heads, self.head_dim)
        q_flat, k_flat = rope_native(
            position_ids, q_flat, k_flat, self.head_dim, self._rope_cos_sin_cache)
        q = q_flat.view(nnz, self.num_heads, self.head_dim)
        k = k_flat.view(nnz, self.num_kv_heads, self.head_dim)
        v = v_flat.view(nnz, self.num_kv_heads, self.head_dim)
        output = torch.empty(nnz, self.num_heads, self.head_dim, dtype=q.dtype, device=q.device)
        dep = torch.ops.kv4rl.unified_kv_cache_update(k, v, self.layer_name)
        torch.ops.kv4rl.unified_attention_with_output(
            q, k, v, output, self.layer_name, kv_cache_dummy_dep=dep,
        )
        # Row-sharded o_proj yields a partial sum per rank; all_reduce completes it.
        attn_out = output.reshape(nnz, self.num_heads * self.head_dim)
        if self.derived_o is not None:
            out = quantized_linear(attn_out, self.derived_o)
        else:
            out = self.o_proj(attn_out)
        return self.tp_ctx.all_reduce(out) if self.tp_ctx is not None else out


def check_rotation_widths(block: int, dims: dict[str, int]) -> None:
    """Refuse a rotation block that does not divide every (rank-local under TP) width it rotates."""
    off = {name: width for name, width in dims.items() if width % block}
    if off:
        listed = ", ".join(f"{name}={width}" for name, width in off.items())
        raise ValueError(
            f"rotation block {block} does not divide {listed}: a block-diagonal Hadamard has to tile "
            "each space it rotates, and under TP that is the rank-local width")


def _rung_block(quant: RolloutQuantPlan) -> int:
    """The block-Hadamard width the plan's W rung asks for, or the default off the rotated grid."""
    weight_quant = quant.weight_quant
    return (weight_quant.block if weight_quant is not None and weight_quant.fmt == "int8-rot"
            else DEFAULT_ROT_BLOCK)


class DecoderLayer(nn.Module):
    """One pre-norm transformer block."""

    def __init__(
        self,
        input_layernorm: nn.Module,
        post_attention_layernorm: nn.Module,
        attn: Attention,
        mlp: nn.Module,
    ):
        super().__init__()
        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm
        self.attn = attn
        self.mlp = mlp

    def forward(self, residual: Tensor, normed: Tensor, position_ids: Tensor):
        """Returns ``(residual, mlp_out)``; the post-MLP add+norm runs in :meth:`Transformer.forward`
        because it needs the next layer's input-norm weight."""
        attn_out = self.attn(normed, position_ids)
        normed2, residual = add_rmsnorm_native(
            attn_out, residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
        )
        mlp_out = self.mlp(normed2)
        return residual, mlp_out


class Transformer(nn.Module):
    """Flat-batch paged-KV forward over ``[nnz]`` input_ids."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        # layer_name -> Attention, the attention ops' ForwardContext lookup.
        self.static_forward_context: dict[str, "Attention"] = {}
        # None until enable_compiled_forward; compiled_forward then falls back to eager.
        self._compiled: CompiledForward | None = None
        # None / 0 on tp=1, where every collective is a no-op.
        self.tp_ctx: Any | None = None
        self.tp_rank: int = 0
        self.quant: RolloutQuantPlan = UNQUANTIZED
        # HF name -> local weight destination filled by Engine.load_tp_weights.
        self.tp_weight_buffers: dict[str, Tensor] = {}
        # HF name -> (derived copy, row offset) for W8 projections, which keep only shape-only bf16
        # parameters; resync quantizes each incoming shard directly into its rows.
        self.streamed_weight_targets: dict[str, tuple[DerivedWeights, int]] = {}

    @classmethod
    def from_hf(cls, hf_model, tp_ctx: Any | None = None,
                quant: RolloutQuantPlan = UNQUANTIZED) -> "Transformer":
        """Build an inference view of an HF causal LM whose leaves are owned buffers filled by
        :meth:`Engine.load_tp_weights`, since sharded HF leaves may be DTensors."""
        m = cls()
        cfg = hf_model.config
        m.config = cfg
        m.tp_ctx = tp_ctx
        m.tp_rank = tp_ctx.tp_rank if tp_ctx is not None else 0
        m.quant = quant

        layer_types = getattr(cfg, "layer_types", None)
        if layer_types is not None and any(t != "full_attention" for t in layer_types):
            raise NotImplementedError(
                "Full-attention models only; got non-full layer_types: "
                f"{set(layer_types)}"
            )

        head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
        rope_theta = float(getattr(cfg, "rope_theta", 10000.0))

        # First floating-point param: an embedding may hold integer codes.
        ref_param = next(p for p in hf_model.parameters() if p.is_floating_point())
        max_pos = int(getattr(cfg, "max_position_embeddings", 4096))
        m._rope_cos_sin_cache = build_rope_cos_sin_cache(
            max_seq_len=max_pos,
            head_dim=head_dim,
            rope_theta=rope_theta,
            device=ref_param.device,
        )

        weight_quant = quant.weight_quant
        if weight_quant is not None and weight_quant.fmt == "int8-rot":
            tp = tp_ctx.tp_size if tp_ctx is not None else 1
            check_rotation_widths(weight_quant.block, {
                "hidden": cfg.hidden_size,
                "attention output": cfg.num_attention_heads * head_dim // tp,
                "mlp intermediate": cfg.intermediate_size // tp,
            })

        for hf_layer in hf_model.model.layers:
            projections = [getattr(hf_layer.self_attn, name, None)
                           for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
            projections += [getattr(hf_layer.mlp, name, None)
                            for name in ("gate_proj", "up_proj", "down_proj")]
            if any(getattr(proj, "bias", None) is not None for proj in projections):
                raise ValueError(
                    "biased q/k/v/o/gate/up/down projections are not supported: the rollout model's "
                    "owned projections carry no bias term, so the bias would be dropped in silence")

        m._build_owned(hf_model, head_dim, rope_theta)
        return m

    def _build_owned(self, hf_model, head_dim: int, rope_theta: float) -> None:
        """Allocate every served leaf empty at its rank-local shape, plus the ``tp_weight_buffers``
        fill map keyed by HF state_dict name."""
        cfg = self.config
        tp = self.tp_ctx.tp_size if self.tp_ctx is not None else 1
        hidden = cfg.hidden_size
        v_local = cfg.vocab_size // tp
        n_q_local = cfg.num_attention_heads // tp
        n_kv_local = cfg.num_key_value_heads // tp
        inter_local = cfg.intermediate_size // tp
        assert cfg.vocab_size % tp == 0, f"vocab_size {cfg.vocab_size} not divisible by tp={tp}"
        assert cfg.intermediate_size % tp == 0, f"intermediate_size {cfg.intermediate_size} not div by tp={tp}"
        dev, dtype = self._rope_cos_sin_cache.device, hf_model.model.embed_tokens.weight.dtype
        stream_w8 = (self.quant.weight_quant is not None
                     and self.quant.weight_quant.fmt in ("fp8", "fp8-blk", "int8-rot"))
        if stream_w8:
            dtype = torch.bfloat16
        bufs: dict[str, Tensor] = {}

        def _linear(out_features: int, in_features: int, *, projection: bool = True) -> nn.Linear:
            device = "meta" if stream_w8 and projection else dev
            return nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)

        def _owned_norm(hf_norm: nn.Module) -> _OwnedNorm:
            # Norms replicate; a DTensor's .shape is already the global shape.
            return _OwnedNorm(hf_norm.weight.shape, getattr(hf_norm, "variance_epsilon"), dev, dtype)

        self.embed_tokens = nn.Embedding(v_local, hidden, device=dev, dtype=dtype)
        self.norm = _owned_norm(hf_model.model.norm)
        self.lm_head = _linear(v_local, hidden, projection=False)
        bufs["model.embed_tokens.weight"] = self.embed_tokens.weight
        bufs["lm_head.weight"] = self.lm_head.weight
        bufs["model.norm.weight"] = self.norm.weight

        for layer_idx, hf_layer in enumerate(hf_model.model.layers):
            hf_attn = hf_layer.self_attn
            qkv_scale, o_scale, gate_up_scale, down_scale = self._layer_in_scales(layer_idx)
            q_proj = _linear(n_q_local * head_dim, hidden)
            k_proj = _linear(n_kv_local * head_dim, hidden)
            v_proj = _linear(n_kv_local * head_dim, hidden)
            o_proj = _linear(hidden, n_q_local * head_dim)
            assert q_proj.weight.shape[0] == n_q_local * head_dim
            hf_q_norm = getattr(hf_attn, "q_norm", None)
            hf_k_norm = getattr(hf_attn, "k_norm", None)
            input_layernorm = _owned_norm(hf_layer.input_layernorm)
            post_attention_layernorm = _owned_norm(hf_layer.post_attention_layernorm)
            rotation = Rotation(_rung_block(self.quant))
            attn = Attention(
                q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
                num_heads=n_q_local, num_kv_heads=n_kv_local, head_dim=head_dim, rope_theta=rope_theta,
                q_norm=_owned_norm(hf_q_norm) if hf_q_norm is not None else None,
                k_norm=_owned_norm(hf_k_norm) if hf_k_norm is not None else None,
                tp_ctx=self.tp_ctx,
                quant=self.quant,
                qkv_in_scale=qkv_scale,
                o_in_scale=o_scale,
                rotation=rotation,
                quant_device=dev if stream_w8 else None,
            )
            attn._rope_cos_sin_cache = self._rope_cos_sin_cache
            attn.layer_name = f"layers.{layer_idx}.attn"
            self.static_forward_context[attn.layer_name] = attn

            gate_proj = _linear(inter_local, hidden)
            up_proj = _linear(inter_local, hidden)
            down_proj = _linear(hidden, inter_local)
            mlp = FusedSwiGLUMLP(_LocalMLP(gate_proj, up_proj, down_proj), tp_ctx=self.tp_ctx,
                                 quant=self.quant, gate_up_in_scale=gate_up_scale,
                                 down_in_scale=down_scale, rotation=rotation,
                                 quant_device=dev if stream_w8 else None)
            self.layers.append(DecoderLayer(
                input_layernorm=input_layernorm,
                post_attention_layernorm=post_attention_layernorm,
                attn=attn,
                mlp=mlp,
            ))
            p = f"model.layers.{layer_idx}"
            if stream_w8:
                qn, kn = q_proj.weight.shape[0], k_proj.weight.shape[0]
                self.streamed_weight_targets.update({
                    f"{p}.self_attn.q_proj.weight": (attn.derived_qkv, 0),
                    f"{p}.self_attn.k_proj.weight": (attn.derived_qkv, qn),
                    f"{p}.self_attn.v_proj.weight": (attn.derived_qkv, qn + kn),
                    f"{p}.self_attn.o_proj.weight": (attn.derived_o, 0),
                    f"{p}.mlp.gate_proj.weight": (mlp.derived_gate_up, 0),
                    f"{p}.mlp.up_proj.weight": (mlp.derived_gate_up, inter_local),
                    f"{p}.mlp.down_proj.weight": (mlp.derived_down, 0),
                })
            bufs[f"{p}.self_attn.q_proj.weight"] = q_proj.weight
            bufs[f"{p}.self_attn.k_proj.weight"] = k_proj.weight
            bufs[f"{p}.self_attn.v_proj.weight"] = v_proj.weight
            bufs[f"{p}.self_attn.o_proj.weight"] = o_proj.weight
            bufs[f"{p}.mlp.gate_proj.weight"] = gate_proj.weight
            bufs[f"{p}.mlp.up_proj.weight"] = up_proj.weight
            bufs[f"{p}.mlp.down_proj.weight"] = down_proj.weight
            bufs[f"{p}.input_layernorm.weight"] = input_layernorm.weight
            bufs[f"{p}.post_attention_layernorm.weight"] = post_attention_layernorm.weight
            if attn.q_norm is not None:
                bufs[f"{p}.self_attn.q_norm.weight"] = attn.q_norm.weight
                bufs[f"{p}.self_attn.k_norm.weight"] = attn.k_norm.weight
        self.tp_weight_buffers = bufs

    def _layer_in_scales(self, layer_idx: int) -> tuple[Tensor | None, ...]:
        """``(qkv, o, gate_up, down)`` awq input-channel scales; all None off the awq path."""
        if self.quant.weight_in_scales is None:
            return (None, None, None, None)
        p = f"model.layers.{layer_idx}"
        return (self._fused_in_scale([f"{p}.self_attn.{n}_proj.weight" for n in ("q", "k", "v")]),
                in_scale_for(self.quant.weight_in_scales, f"{p}.self_attn.o_proj.weight"),
                self._fused_in_scale([f"{p}.mlp.{n}_proj.weight" for n in ("gate", "up")]),
                in_scale_for(self.quant.weight_in_scales, f"{p}.mlp.down_proj.weight"))

    def _fused_in_scale(self, names: list[str]) -> Tensor:
        """The single scale a fused projection folds; refuses a group whose leaves were calibrated apart."""
        scales = [in_scale_for(self.quant.weight_in_scales, n) for n in names]
        if any(not torch.equal(s, scales[0]) for s in scales[1:]):
            raise NotImplementedError(
                f"awq scales differ across the fused group {names}: the fold is applied to the "
                "activation the group shares, so it has to be searched under one scale")
        return scales[0]

    def embed(self, input_ids: Tensor) -> Tensor:
        """Vocab-parallel embedding under TP: out-of-shard ids read zero rows, and all_reduce sums
        each token's row from its owning rank."""
        if self.tp_ctx is None:
            return self.embed_tokens(input_ids)
        v_local = self.embed_tokens.weight.shape[0]
        shifted = input_ids - self.tp_rank * v_local
        mask = (shifted >= 0) & (shifted < v_local)
        emb = self.embed_tokens(torch.where(mask, shifted, torch.zeros_like(shifted)))
        emb = torch.where(mask.unsqueeze(-1), emb, torch.zeros_like(emb))
        return self.tp_ctx.all_reduce(emb)

    def forward(
        self,
        input_ids: Tensor,                      # [nnz] int64
        position_ids: Tensor,                   # [nnz] int64
    ) -> Tensor:                                 # [nnz, hidden_size]; lm_head runs in compute_logits
        # Each layer boundary fuses the residual add into the next norm; layer 0's norm stands alone.
        residual = self.embed(input_ids)
        l0_norm = self.layers[0].input_layernorm
        normed = rmsnorm_native(residual, l0_norm.weight, l0_norm.variance_epsilon)

        last_idx = len(self.layers) - 1
        for layer_idx, layer in enumerate(self.layers):
            residual, mlp_out = layer(residual, normed, position_ids=position_ids)
            if layer_idx < last_idx:
                next_norm = self.layers[layer_idx + 1].input_layernorm
            else:
                next_norm = self.norm
            normed, residual = add_rmsnorm_native(
                mlp_out, residual, next_norm.weight, next_norm.variance_epsilon)
        return normed

    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        """lm_head outside the compiled region; under TP the local ``[M, V/tp]`` logits are gathered to
        ``[M, V]`` with a raw collective that captures into the CUDA graph."""
        local = self.lm_head(hidden_states)
        return self.tp_ctx.all_gather_logits(local) if self.tp_ctx is not None else local

    def enable_compiled_forward(self, backend: Any) -> None:
        self._compiled = CompiledForward(self.forward, backend=backend)

    def compiled_forward(self, **kwargs) -> Tensor:
        """The compiled forward if armed, else eager ``forward``."""
        if self._compiled is not None:
            return self._compiled(**kwargs)
        return self.forward(**kwargs)
