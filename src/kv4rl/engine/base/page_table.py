"""Paged KV-cache page table metadata; the physical KV pool is owned by the Engine."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ..triton import (
    build_selected_indices_triton,
    insert_kv_triton,
    rebuild_indices_triton,
)


class PageTable:
    """Block table over a free-list page pool; allocation reads CPU mirrors so decode never syncs.
    Invariants: every slot owns >= 1 page, and the free-list plus live pages partition ``[0, num_blocks)``."""

    def __init__(
        self,
        page_size: int,
        max_num_seqs: int,
        max_num_pages_per_request: int,
        num_blocks: int,
        device: torch.device,
    ):
        self.page_size = page_size
        self.max_num_seqs = max_num_seqs
        self.max_num_pages_per_request = max_num_pages_per_request
        self.num_blocks = num_blocks
        self.device = device

        self.cachelens = torch.zeros(max_num_seqs, dtype=torch.int32, device=device)
        self.num_allocated_pages = torch.ones(max_num_seqs, dtype=torch.int32, device=device)
        # Authoritative CPU copy of the per-slot page count; equals the device copy at step boundaries.
        self.num_allocated_pages_cpu = torch.ones(max_num_seqs, dtype=torch.int32, pin_memory=True)

        # Passed to FlashInfer plan() as ``seq_lens`` to skip its internal D2H sync; also drives allocation.
        self.cachelens_cpu = torch.zeros(max_num_seqs, dtype=torch.int32, pin_memory=True)

        # Slot r owns ``slot_pages[r*M : r*M + num_allocated_pages[r]]`` (free-list ids, not r*M+k).
        self.slot_pages = torch.zeros(
            max_num_seqs * max_num_pages_per_request, dtype=torch.int32, device=device,
        )
        self.slot_pages_cpu = torch.zeros(
            max_num_seqs * max_num_pages_per_request, dtype=torch.int32, pin_memory=True,
        )
        # FIFO ring of free page ids; its order decides page placement, so only _pop_pages/_push_pages
        # touch it.
        self._free_ring = np.arange(num_blocks, dtype=np.int32)
        self._free_head = 0
        self._free_count = num_blocks

        self.paged_kv_indptr = torch.zeros(max_num_seqs + 1, dtype=torch.int32, device=device)
        self.paged_kv_indices = torch.zeros(
            max_num_seqs * max_num_pages_per_request,
            dtype=torch.int32, device=device,
        )
        self.paged_kv_last_page_len = torch.zeros(max_num_seqs, dtype=torch.int32, device=device)

        # Host copies for FlashInfer's host-side decode planner, so planning needs no D2H sync.
        self.paged_kv_indptr_cpu = torch.zeros(max_num_seqs + 1, dtype=torch.int32)
        self.paged_kv_last_page_len_cpu = torch.zeros(max_num_seqs, dtype=torch.int32, pin_memory=True)

        # Pinned scratch reused every step; the runner's staging event bounds reuse at depth 1.
        self.plan_scratch_pages = torch.zeros(max_num_seqs, dtype=torch.int32, pin_memory=True)
        self._zeros_i32 = torch.zeros(max_num_seqs, dtype=torch.int32)

    def refresh_plan_mirrors_cpu(self, size: int) -> None:
        """Recompute the CPU plan mirrors for the first ``size`` slots from ``cachelens_cpu``.
        Relies on ``num_allocated_pages == max(1, ceil(cachelens / page))``."""
        page = self.page_size
        cl = self.cachelens_cpu[:size]
        s = self.plan_scratch_pages[:size]           # in-place chain: no per-step temporaries
        torch.add(cl, page - 1, out=s)
        s.floor_divide_(page)
        s.clamp_(min=1)
        self.paged_kv_indptr_cpu[0] = 0
        torch.cumsum(s, dim=0, out=self.paged_kv_indptr_cpu[1 : size + 1])
        last = self.paged_kv_last_page_len_cpu[:size]
        torch.sub(cl, 1, out=s)
        s.remainder_(page)
        s.add_(1)
        torch.where(cl > 0, s, self._zeros_i32[:size], out=last)

    def insert_kv(self, dec_lens, dec_lens_cpu):
        """Insert KV tokens without a sync; ``dec_lens_cpu`` drives the CPU mirror and page allocation."""
        dec_cpu = self._as_cpu_len_tensor(dec_lens_cpu)
        self.cachelens_cpu.add_(dec_cpu)
        self._grow_pages(self.cachelens_cpu)

        dec = self._as_len_tensor(dec_lens)
        insert_kv_triton(
            dec_lens=dec,
            num_pages=self.num_allocated_pages,
            cachelens=self.cachelens,
            paged_kv_indptr=self.paged_kv_indptr,
            paged_kv_indices=self.paged_kv_indices,
            last_page_len=self.paged_kv_last_page_len,
            slot_pages=self.slot_pages,
            page_size=self.page_size,
            max_pages_per_req=self.max_num_pages_per_request,
        )

    def insert_kv_decode(self, dec_lens, dec_lens_cpu, width: int) -> None:
        """:meth:`insert_kv` specialised to 0/1 lengths over ``[0, width)``.
        Growers pop in ascending slot order so page ids match ``_grow_pages``."""
        dec_cpu = self._as_cpu_len_tensor(dec_lens_cpu)
        page = self.page_size
        M = self.max_num_pages_per_request
        base = self.cachelens_cpu.numpy()[:width]
        dec = dec_cpu.numpy()[:width]
        old = self.num_allocated_pages_cpu.numpy()[:width]
        need = (base + dec + page - 1) // page
        grow = np.where(dec >= 1, need - old, 0)
        growers = np.nonzero(grow > 0)[0]
        if growers.size:
            counts = grow[growers].astype(np.int64)
            pages = self._pop_pages(int(counts.sum()))
            reps = np.repeat(growers, counts)
            offs = np.arange(len(reps), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
            sp = self.slot_pages_cpu.numpy().reshape(-1, M)
            sp[reps, old[growers].repeat(counts) + offs] = pages
            self.num_allocated_pages_cpu.numpy()[growers] = need[growers]
            self.slot_pages.copy_(self.slot_pages_cpu, non_blocking=True)
        base += dec                                         # in place: advances cachelens_cpu[:width]

        dec = self._as_len_tensor(dec_lens)
        insert_kv_triton(
            dec_lens=dec,
            num_pages=self.num_allocated_pages,
            cachelens=self.cachelens,
            paged_kv_indptr=self.paged_kv_indptr,
            paged_kv_indices=self.paged_kv_indices,
            last_page_len=self.paged_kv_last_page_len,
            slot_pages=self.slot_pages,
            page_size=self.page_size,
            max_pages_per_req=self.max_num_pages_per_request,
        )

    @property
    def free_count(self) -> int:
        """Unassigned pages in the free-list (CPU-owned, sync-free)."""
        return self._free_count

    def _pop_pages(self, k: int) -> np.ndarray:
        assert k <= self._free_count, f"free-list underflow: want {k}, have {self._free_count}"
        cap = len(self._free_ring)
        idx = (self._free_head + np.arange(k)) % cap
        self._free_head = (self._free_head + k) % cap
        self._free_count -= k
        return self._free_ring[idx]

    def _push_pages(self, pages: np.ndarray) -> None:
        cap = len(self._free_ring)
        tail = (self._free_head + self._free_count) % cap
        idx = (tail + np.arange(len(pages))) % cap
        self._free_ring[idx] = pages
        self._free_count += len(pages)

    def clear_metadata(self) -> None:
        """Reset to all pages free, then one fresh page per slot; the physical KV pool is untouched."""
        B = self.max_num_seqs
        M = self.max_num_pages_per_request
        dev = self.device

        self.cachelens.zero_()
        self.cachelens_cpu.zero_()
        self.paged_kv_last_page_len.zero_()
        self.num_allocated_pages.fill_(1)
        self.num_allocated_pages_cpu.fill_(1)

        self._free_ring = np.arange(self.num_blocks, dtype=np.int32)
        self._free_head = 0
        self._free_count = self.num_blocks
        self.slot_pages_cpu.zero_()
        self.slot_pages_cpu[:: M][:B] = torch.from_numpy(self._pop_pages(B))
        self.slot_pages.copy_(self.slot_pages_cpu, non_blocking=True)

        torch.arange(B + 1, dtype=torch.int32, device=dev, out=self.paged_kv_indptr)
        rebuild_indices_triton(
            num_pages=self.num_allocated_pages,
            paged_kv_indptr=self.paged_kv_indptr,
            paged_kv_indices=self.paged_kv_indices,
            slot_pages=self.slot_pages,
            max_pages_per_req=M,
        )

    def clear_slots(self, slots: list[int]) -> None:
        """Zero the given free slots' cachelen, keeping their baseline page and the free-list.
        A slot reused as decode-graph padding holds a dummy cachelen of 1 that a new prefill must not inherit."""
        if not slots:
            return
        idx = torch.tensor(slots, device=self.cachelens.device, dtype=torch.long)
        self.cachelens[idx] = 0
        self.cachelens_cpu[slots] = 0
        self.paged_kv_last_page_len[idx] = 0
        self.num_allocated_pages[idx] = 1
        self.num_allocated_pages_cpu[slots] = 1
        torch.cumsum(self.num_allocated_pages, dim=0, out=self.paged_kv_indptr[1:])
        self.paged_kv_indptr[0] = 0
        rebuild_indices_triton(
            num_pages=self.num_allocated_pages,
            paged_kv_indptr=self.paged_kv_indptr,
            paged_kv_indices=self.paged_kv_indices,
            slot_pages=self.slot_pages,
            max_pages_per_req=self.max_num_pages_per_request,
        )

    def condense(self, perm: list[int]) -> None:
        """Swap-remove compaction with the same ``perm`` as :meth:`SlotTable.condense`. Survivor pages
        travel with their row, dropped slots free theirs, and vacated slots get one fresh page."""
        M = self.max_num_pages_per_request
        k = len(perm)
        n = self.max_num_seqs
        perm_np = np.asarray(perm, dtype=np.int64)
        sp = self.slot_pages_cpu.numpy().reshape(n, M)
        cl = self.cachelens_cpu.numpy()
        nap = self.num_allocated_pages_cpu.numpy()

        # Slots absent from perm return every allocated page, pushed in ascending slot then page order.
        kept_mask = np.zeros(n, dtype=bool)
        kept_mask[perm_np] = True
        dropped = np.nonzero(~kept_mask)[0]
        counts = nap[dropped].astype(np.int64)
        reps = np.repeat(dropped, counts)
        offs = np.arange(len(reps), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        self._push_pages(sp[reps, offs])

        # Moving sources are all >= k and destinations < k, so the in-place row copy needs no clone.
        moved = np.nonzero(perm_np != np.arange(k))[0]
        if moved.size:
            src = perm_np[moved]
            sp[moved] = sp[src]
            cl[moved] = cl[src]
            nap[moved] = nap[src]

        # A vacated slot's first page is now aliased by a survivor or freed, so it needs a fresh one.
        if k < n:
            sp[k:, 0] = self._pop_pages(n - k)
            cl[k:] = 0
            nap[k:] = 1

        self.cachelens.copy_(self.cachelens_cpu, non_blocking=True)
        self.num_allocated_pages.copy_(self.num_allocated_pages_cpu, non_blocking=True)
        self.slot_pages.copy_(self.slot_pages_cpu, non_blocking=True)

        torch.cumsum(self.num_allocated_pages, dim=0, out=self.paged_kv_indptr[1:])
        self.paged_kv_indptr[0] = 0
        rebuild_indices_triton(
            num_pages=self.num_allocated_pages,
            paged_kv_indptr=self.paged_kv_indptr,
            paged_kv_indices=self.paged_kv_indices,
            slot_pages=self.slot_pages,
            max_pages_per_req=M,
        )
        self.refresh_plan_mirrors_cpu(k)
        self.paged_kv_last_page_len[:k].copy_(self.paged_kv_last_page_len_cpu[:k], non_blocking=True)
        # Vacated slots are empty: clear their stale last-page-len.
        self.paged_kv_last_page_len[k:] = 0

    build_selected_indices = staticmethod(build_selected_indices_triton)

    def _grow_pages(self, new_cachelens: Tensor) -> None:
        """Pop pages for slots that crossed a page boundary and push the block table to the GPU.
        Mirrors the kernel's ``max(1, ceil(cachelens/page))`` so the free-list stays in lockstep."""
        page = self.page_size
        M = self.max_num_pages_per_request
        new = new_cachelens.tolist()
        dirty = False
        for r in range(self.max_num_seqs):
            old_pages = int(self.num_allocated_pages_cpu[r])
            new_pages = self._num_pages_for(new[r], page)
            if new_pages <= old_pages:
                continue
            base = r * M
            pages = self._pop_pages(new_pages - old_pages)
            for k, page_id in enumerate(pages):
                self.slot_pages_cpu[base + old_pages + k] = int(page_id)
            self.num_allocated_pages_cpu[r] = new_pages
            dirty = True
        if dirty:
            self.slot_pages.copy_(self.slot_pages_cpu, non_blocking=True)

    @staticmethod
    def _num_pages_for(cachelens: int, page: int) -> int:
        return max(1, (cachelens + page - 1) // page)

    def _as_cpu_len_tensor(self, lens) -> Tensor:
        if isinstance(lens, torch.Tensor):
            return lens.to(device="cpu", dtype=torch.int32)
        if isinstance(lens, (int, float)):
            return torch.full((self.max_num_seqs,), int(lens), dtype=torch.int32)
        return torch.tensor(lens, dtype=torch.int32)

    def _as_len_tensor(self, lens) -> Tensor:
        if isinstance(lens, torch.Tensor):
            return lens.to(device=self.device, dtype=torch.int32)

        if isinstance(lens, (int, float)):
            return torch.full((self.max_num_seqs,), int(lens), device=self.device, dtype=torch.int32)

        return torch.tensor(lens, device=self.device, dtype=torch.int32)
