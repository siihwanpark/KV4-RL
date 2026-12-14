"""Paged KV arenas for a sub-byte rung: packed codes, their (scale, min) meta, a bf16 scratch, the band."""
from __future__ import annotations

import torch
from torch import Tensor

from ...quant.rollout import KVQuantSpec
from .forward_context import KVBandPlan
from .vmm import KVVMMPool


class PackedKVPools:
    """The arenas, their live views, and the release/acquire cycle over all of them."""

    def __init__(self, num_layers: int, num_blocks: int, scratch_pages: int, max_num_seqs: int,
                 page_size: int, kv_heads: int, head_dim: int, spec: KVQuantSpec,
                 device: torch.device):
        self.spec = spec
        self.band_width = spec.sink + spec.window
        # Identity slot -> side-row map; a tensor because the write kernel takes a map.
        self.write_slots = torch.arange(
            max_num_seqs, dtype=torch.int32, device=device) if self.band_width else None
        # Indexed by slot, not page, plus one discard row for tokens a step writes outside the band.
        self.side_vmm = KVVMMPool(
            (num_layers, 2, max_num_seqs + 1, self.band_width, kv_heads, head_dim),
            side_dtype(spec), device) if self.band_width else None
        # The INT8 side's scale ring: one scale per (token, kv head) at the side pool's rows.
        self.side_scale_vmm = KVVMMPool(
            (num_layers, 2, max_num_seqs + 1, self.band_width, kv_heads),
            torch.float16, device) if self.band_width else None
        self.codes_vmm = KVVMMPool(
            (num_layers, num_blocks, 2, page_size, kv_heads, head_dim * spec.bits // 8),
            torch.uint8, device)
        self.meta_vmm = KVVMMPool(
            (num_layers, num_blocks, 2, page_size, kv_heads, head_dim // spec.group, 2),
            torch.float16, device)
        self.scratch_vmm = KVVMMPool(
            (scratch_pages, 2, page_size, kv_heads, head_dim), torch.bfloat16, device)
        self.codes: Tensor | None = None
        self.meta: Tensor | None = None
        self.scratch: Tensor | None = None
        self.side: Tensor | None = None
        self.side_scale: Tensor | None = None
        self.acquire()
        self.zero()

    @property
    def resident(self) -> bool:
        """Whether the arenas are mapped."""
        return self.codes is not None

    def acquire(self) -> None:
        self.codes_vmm.wake_up()
        self.meta_vmm.wake_up()
        self.scratch_vmm.wake_up()
        self.codes = self.codes_vmm.tensor
        self.meta = self.meta_vmm.tensor
        self.scratch = self.scratch_vmm.tensor
        if self.side_vmm is not None:
            self.side_vmm.wake_up()
            self.side = self.side_vmm.tensor
        if self.side_scale_vmm is not None:
            self.side_scale_vmm.wake_up()
            self.side_scale = self.side_scale_vmm.tensor

    def release(self) -> None:
        self.codes_vmm.sleep()
        self.meta_vmm.sleep()
        self.scratch_vmm.sleep()
        if self.side_vmm is not None:
            self.side_vmm.sleep()
        if self.side_scale_vmm is not None:
            self.side_scale_vmm.sleep()
        self.codes = self.meta = self.scratch = self.side = self.side_scale = None

    def close(self) -> None:
        self.codes_vmm.close()
        self.meta_vmm.close()
        self.scratch_vmm.close()
        if self.side_vmm is not None:
            self.side_vmm.close()
        if self.side_scale_vmm is not None:
            self.side_scale_vmm.close()
        self.codes = self.meta = self.scratch = self.side = self.side_scale = None

    def zero(self) -> None:
        """Zero every arena; a no-op while they are released."""
        if not self.resident:
            return
        self.codes.zero_()
        self.meta.zero_()
        self.scratch.zero_()
        if self.side is not None:
            self.side.zero_()
        if self.side_scale is not None:
            self.side_scale.zero_()

    def condense_side(self, perm: list[int]) -> None:
        """Move each survivor's side rows (and INT8 scales) under the swap-remove ``perm``; no-op off a band.
        Row by row to avoid a gather spike; in place is safe as ``finish_perm`` keeps ``perm[i] >= i``."""
        if self.side is None:
            return
        for dst, src in enumerate(perm):
            if dst != src:
                self.side[:, :, dst].copy_(self.side[:, :, src])
                if self.side_scale is not None:
                    self.side_scale[:, :, dst].copy_(self.side_scale[:, :, src])

    @staticmethod
    def side_bytes(num_layers: int, max_num_seqs: int, kv_heads: int, head_dim: int,
                   spec: KVQuantSpec) -> int:
        """Device bytes of the side pool, including its fp16 scales.
        Charged apart from ``bytes_per_page`` because the band is per slot and does not grow with the pool."""
        if not (spec.sink or spec.window):
            return 0
        elem = torch.empty((), dtype=side_dtype(spec)).element_size()
        scale = 2
        return (num_layers * 2 * (max_num_seqs + 1) * (spec.sink + spec.window)
                * kv_heads * (head_dim * elem + scale))

    @staticmethod
    def bytes_per_page(num_layers: int, page_size: int, kv_heads: int, head_dim: int,
                       spec: KVQuantSpec) -> int:
        """Device bytes one page of the shared budget costs, including the bf16 scratch that grows with it."""
        per_slot = head_dim * spec.bits // 8 + (head_dim // spec.group) * 4
        elem = torch.empty((), dtype=torch.bfloat16).element_size()
        return 2 * page_size * kv_heads * (num_layers * per_slot + head_dim * elem)


def side_dtype(spec: KVQuantSpec) -> torch.dtype:
    """Storage dtype of the band's side rows, the one definition every reader of the pool shares."""
    return torch.int8


def alloc_band_plan(slots: Tensor, write_slots: Tensor, pages: int,
                    device: torch.device) -> KVBandPlan:
    """Per-step band buffers for a decode group of ``slots`` over at most ``pages`` quantized pages.
    Zeroed, since a captured graph bakes these addresses and entries the publish skips must read 0."""
    batch = slots.numel()
    return KVBandPlan(
        slots=slots,
        write_slots=write_slots,
        end=torch.zeros(batch, dtype=torch.int32, device=device),
        cold_end=torch.zeros(batch, dtype=torch.int32, device=device),
        active=torch.zeros(batch, dtype=torch.int32, device=device),
        kv_indptr=torch.zeros(batch + 1, dtype=torch.int32, device=device),
        kv_indices=torch.zeros(pages, dtype=torch.int32, device=device),
        kv_last_page_len=torch.zeros(batch, dtype=torch.int32, device=device),
    )
