"""Triton kernels for sync-free paged KV cache state management."""

import torch
import triton
import triton.language as tl


@triton.jit
def _update_kv_state_kernel(
    dec_lens_ptr,
    num_pages_ptr,
    last_page_len_ptr,
    cachelens_ptr,
    page_size: tl.constexpr,
):
    row = tl.program_id(0)
    dec = tl.load(dec_lens_ptr + row)
    if dec <= 0:
        return

    old_pages = tl.load(num_pages_ptr + row)
    old_tail = tl.load(last_page_len_ptr + row)
    old_cache = tl.load(cachelens_ptr + row)

    total_after = (old_pages - 1) * page_size + old_tail + dec
    new_pages = (total_after - 1) // page_size + 1
    new_tail = (total_after - 1) % page_size + 1

    tl.store(num_pages_ptr + row, new_pages)
    tl.store(last_page_len_ptr + row, new_tail)
    tl.store(cachelens_ptr + row, old_cache + dec)


@triton.jit
def _gather_indices_kernel(
    slot_pages_ptr,
    indptr_ptr,
    indices_ptr,
    max_pages_per_req: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(indptr_ptr + row)
    end = tl.load(indptr_ptr + row + 1)
    num_pages = end - start
    base = row * max_pages_per_req

    for blk in range(0, max_pages_per_req, BLOCK):
        offsets = blk + tl.arange(0, BLOCK)
        mask = offsets < num_pages
        pages = tl.load(slot_pages_ptr + base + offsets, mask=mask)
        tl.store(indices_ptr + start + offsets, pages.to(tl.int32), mask=mask)


@triton.jit
def _gather_selected_indices_kernel(
    slot_ids_ptr,
    slot_pages_ptr,
    indptr_ptr,
    indices_ptr,
    max_pages_per_req: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(indptr_ptr + row)
    end = tl.load(indptr_ptr + row + 1)
    num_pages = end - start
    slot_id = tl.load(slot_ids_ptr + row)
    base = slot_id * max_pages_per_req

    for blk in range(0, max_pages_per_req, BLOCK):
        offsets = blk + tl.arange(0, BLOCK)
        mask = offsets < num_pages
        pages = tl.load(slot_pages_ptr + base + offsets, mask=mask)
        tl.store(indices_ptr + start + offsets, pages.to(tl.int32), mask=mask)


def insert_kv_triton(
    dec_lens,
    num_pages,
    last_page_len,
    cachelens,
    paged_kv_indptr,
    paged_kv_indices,
    slot_pages,
    page_size: int,
    max_pages_per_req: int,
):
    """Insert KV tokens without GPU->CPU synchronization."""
    batch_size = num_pages.shape[0]
    _update_kv_state_kernel[(batch_size,)](
        dec_lens_ptr=dec_lens,
        num_pages_ptr=num_pages,
        last_page_len_ptr=last_page_len,
        cachelens_ptr=cachelens,
        page_size=page_size,
    )

    torch.cumsum(num_pages, dim=0, out=paged_kv_indptr[1:])
    block = max(1, min(128, triton.next_power_of_2(max_pages_per_req)))
    _gather_indices_kernel[(batch_size,)](
        slot_pages_ptr=slot_pages,
        indptr_ptr=paged_kv_indptr,
        indices_ptr=paged_kv_indices,
        max_pages_per_req=max_pages_per_req,
        BLOCK=block,
    )


def rebuild_indices_triton(
    num_pages,
    paged_kv_indptr,
    paged_kv_indices,
    slot_pages,
    max_pages_per_req: int,
):
    """Re-gather CSR indptr/indices from per-slot page counts + the stored block table."""
    batch_size = num_pages.shape[0]
    torch.cumsum(num_pages, dim=0, out=paged_kv_indptr[1:])

    block = max(1, min(128, triton.next_power_of_2(max_pages_per_req)))
    _gather_indices_kernel[(batch_size,)](
        slot_pages_ptr=slot_pages,
        indptr_ptr=paged_kv_indptr,
        indices_ptr=paged_kv_indices,
        max_pages_per_req=max_pages_per_req,
        BLOCK=block,
    )


def build_selected_indices_triton(
    slot_ids,
    num_pages,
    paged_kv_indptr,
    paged_kv_indices,
    slot_pages,
    max_pages_per_req: int,
):
    """Gather compact CSR indices for an arbitrary ordered subset of logical slots."""
    batch_size = num_pages.shape[0]
    torch.cumsum(num_pages, dim=0, out=paged_kv_indptr[1:])

    block = max(1, min(128, triton.next_power_of_2(max_pages_per_req)))
    _gather_selected_indices_kernel[(batch_size,)](
        slot_ids_ptr=slot_ids,
        slot_pages_ptr=slot_pages,
        indptr_ptr=paged_kv_indptr,
        indices_ptr=paged_kv_indices,
        max_pages_per_req=max_pages_per_req,
        BLOCK=block,
    )
