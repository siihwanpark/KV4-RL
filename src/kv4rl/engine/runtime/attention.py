"""Custom attention ops, following vLLM's split KV-write / attention-with-output topology."""
from __future__ import annotations

import flashinfer
import torch
from flashinfer.decode import fast_decode_plan
from torch.library import Library, infer_schema

from kv4rl.quant.rollout import to_e4m3

from ..native.int4_kv import band_ops, int4_paged_decode_attention_cuda, q8_snap_cuda
from ..triton.kv_quant import kv_quant_write_triton
from .forward_context import get_forward_context

kv4rl_lib = Library("kv4rl", "FRAGMENT")

def _register(op_name: str, op_func, fake_impl, mutates_args) -> None:
    # Mirrors vLLM's direct_register_custom_op.
    schema_str = infer_schema(op_func, mutates_args=mutates_args)
    kv4rl_lib.define(op_name + schema_str)
    kv4rl_lib.impl(op_name, op_func, dispatch_key="CUDA")
    kv4rl_lib._register_fake(op_name, fake_impl)


def get_attention_context(layer_name: str):
    ctx = get_forward_context()
    wrapper = ctx.attn_metadata[layer_name]
    attn_layer = ctx.no_compile_layers[layer_name]
    kv_cache = attn_layer.kv_cache_layer
    append_meta = ctx.append_metadata[layer_name]
    return wrapper, attn_layer, kv_cache, append_meta


def unified_kv_cache_update(
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """KV write as a split-point op; its dummy return feeds the attention op so torch.compile keeps
    write-before-read order."""
    _, attn_layer, kv_cache, append_meta = get_attention_context(layer_name)
    # Quantize on write so every later read, including the current token's, sees the quantized value.
    if attn_layer.kv_codes_layer is not None:
        # One kernel rotates, quantizes and scatters, so nothing rounds the codes twice; a band rung
        # writes its side pool in the same launch.
        common = (key, value, attn_layer.kv_codes_layer, attn_layer.kv_meta_layer,
                  append_meta.batch_indices, append_meta.positions, append_meta.kv_indices,
                  append_meta.kv_indptr)
        if attn_layer.kv_side_layer is None:
            kv_quant_write_triton(*common, attn_layer.kv_quant)
        else:
            band_ops.band_write(*common, append_meta.kv_last_page_len, attn_layer.kv_quant,
                                side=attn_layer.kv_side_layer,
                                side_scale=attn_layer.kv_side_scale_layer,
                                slots=get_forward_context().packed_kv.band.write_slots)
        return torch.empty(0, device=key.device, dtype=key.dtype)
    written_key, written_value = key, value
    if attn_layer.kv_quant is not None:
        # Explicit cast rather than the append kernel's implicit conversion, so the rounding is
        # defined here.
        written_key = to_e4m3(key)
        written_value = to_e4m3(value)
    flashinfer.append_paged_kv_cache(
        append_key=written_key,
        append_value=written_value,
        batch_indices=append_meta.batch_indices,
        positions=append_meta.positions,
        paged_kv_cache=kv_cache,
        kv_indices=append_meta.kv_indices,
        kv_indptr=append_meta.kv_indptr,
        kv_last_page_len=append_meta.kv_last_page_len,
        kv_layout="NHD",
    )
    # Meta must match unified_kv_cache_update_fake, which torch.compile traced from ``key`` — an fp8
    # pool would otherwise make the traced dummy and the launched one disagree on dtype.
    return torch.empty(0, device=kv_cache.device, dtype=key.dtype)


def unified_kv_cache_update_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty(0, device=key.device, dtype=key.dtype)


_register("unified_kv_cache_update", unified_kv_cache_update, unified_kv_cache_update_fake,
          mutates_args=[])


def unified_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    # Unread; accepting it creates the write-before-read dependency across the split.
    del kv_cache_dummy_dep
    wrapper, attn_layer, kv_cache, _ = get_attention_context(layer_name)
    ctx = get_forward_context()
    if attn_layer.kv_codes_layer is not None:
        _packed_attention(query, key, value, output, attn_layer, ctx.packed_kv)
        return
    wrapper.run(query, kv_cache, out=output)


def unified_attention_with_output_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    return


_register("unified_attention_with_output", unified_attention_with_output,
          unified_attention_with_output_fake, mutates_args=["output"])


def _packed_attention(query, key, value, output, attn_layer, plan) -> None:
    """Attention over the packed INT-b pools: dequant-in-kernel for decode rows, bf16 for prefill rows.
    Prefill queries see their own chunk unquantized; a cached prefix is assembled into staging first."""
    spec = attn_layer.kv_quant
    if plan.raw_prefill is not None:
        raw, rows = plan.raw_prefill, plan.first_decode_row
        key, value = key[:rows], value[:rows]
        if raw.key is not None:
            band_ops.prefill_assemble(
                attn_layer.kv_codes_layer, attn_layer.kv_meta_layer, attn_layer.kv_side_layer,
                attn_layer.kv_side_scale_layer, key, value, raw.key, raw.value, raw.kv_indptr,
                raw.qo_indptr, raw.prefix_lens, raw.page_indptr, raw.page_indices, raw.slots, spec)
            key, value = raw.key, raw.value
        raw.wrapper.run(query[:rows], key, value, out=output[:rows])
    if plan.first_decode_row == query.shape[0]:
        return
    # Once per layer, before both readers: the band's side pass and the int4 decode.
    q8_snap_cuda(query[plan.first_decode_row:], plan.q8_query, plan.q8_query_natural,
                 plan.sm_scale, attn_layer.kv_quant.rotate_k)
    if plan.band is not None:
        # Writes partials the int4 kernel's merge folds in, so it runs first. The last side row is
        # the write's discard row and belongs to no slot.
        decode_q = query[plan.first_decode_row:]
        side, band = attn_layer.kv_side_layer, plan.band
        scale = attn_layer.kv_side_scale_layer
        scale_k, scale_v = scale[0, :-1], scale[1, :-1]
        band_ops.band_attention(
            decode_q, side[0, :-1], side[1, :-1], scale_k, scale_v,
            band.slots, band.end, band.cold_end, spec.sink, spec.window, plan.sm_scale,
            plan.partial_out, plan.partial_lse, plan.split_plan,
            rotate_q=spec.rotate_k, q8_query=plan.q8_query_natural)
    csr = plan if plan.band is None else plan.band     # both carry the same CSR triple
    common = (query[plan.first_decode_row:], attn_layer.kv_codes_layer, attn_layer.kv_meta_layer,
              csr.kv_indptr, csr.kv_indices, csr.kv_last_page_len, spec,
              plan.sm_scale, output[plan.first_decode_row:], plan.partial_out, plan.partial_lse)
    int4_paged_decode_attention_cuda(*common, plan.split_plan, rotate_q=spec.rotate_k,
                                     q8=plan.q8_query)


def fast_plan_decode(
    wrapper, page_table, size, *, num_qo_heads, num_kv_heads, head_dim, page_size, dtype, kv_dtype,
    sm_scale, first,
):
    """Plan ``wrapper`` over the first ``size`` slots: a full plan when ``first``, else a sync-free replan
    from CPU mirrors. ``kv_dtype`` is separate because a plan naming the wrong pool type reads garbage."""
    if first:
        wrapper.plan(
            indptr=page_table.paged_kv_indptr[: size + 1],
            indices=page_table.paged_kv_indices,
            last_page_len=page_table.paged_kv_last_page_len[:size],
            seq_lens=page_table.cachelens_cpu[:size],
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, page_size=page_size,
            q_data_type=dtype, kv_data_type=kv_dtype,
        )
        return
    page_table.refresh_plan_mirrors_cpu(size)
    indptr_cpu = page_table.paged_kv_indptr_cpu[: size + 1]
    fast_decode_plan(
        wrapper,
        indptr=indptr_cpu,
        indices=page_table.paged_kv_indices,
        last_page_len=page_table.paged_kv_last_page_len_cpu[:size],
        num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads,
        head_dim=head_dim, page_size=page_size,
        pos_encoding_mode="NONE", window_left=-1, logits_soft_cap=0.0,
        q_data_type=dtype, kv_data_type=kv_dtype, sm_scale=sm_scale,
        non_blocking=True, fixed_split_size=-1, disable_split_kv=False,
        global_override_indptr_cpu=indptr_cpu,
    )
