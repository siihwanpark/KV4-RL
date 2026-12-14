"""GPU-driven generation step loop over the slot table, page table, scheduler and model."""
from __future__ import annotations

import functools
from dataclasses import dataclass
from itertools import accumulate
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from .base.sampling import (
    SamplingParams, sample_tokens, sample_tokens_logprobs,
)
from .base.scheduler import StepSchedule
from .base.sequence import Sequence, Status
from .buffers import DecodeKvLens, MixedStepPlan, OutputSlots, StepBuffers
from .native.int4_kv import alloc_q8_snap
from .native.int4_kv import plan_decode_splits
from .native.int4_kv import view_decode_splits
from .native.int4_kv import publish_decode_split_plan
from .native.int4_kv.band_ops import band_publish
from .runtime.attention import fast_plan_decode
from .runtime.band import side_slot_count
from .runtime.forward_context import (
    AppendMetadata, KVBandPlan, PackedKVPlan, RawPrefillPlan, set_forward_context,
)
from .runtime.packed_kv import alloc_band_plan
from .triton.continuous import scatter_decode_tokens


@dataclass
class AsyncOutput:
    """One-deep async D2H of a step's sampled tokens, resolved one step late.
    A pending carries the step's ``Sequence`` objects, not slots, since a condense may move slots first."""

    stream: torch.cuda.Stream
    pending: tuple | None = None

    def enqueue(self, tokens: Tensor, seqs: list) -> tuple | None:
        default = torch.cuda.current_stream()
        self.stream.wait_stream(default)                       # order D2H after this step's sampling
        with torch.cuda.stream(self.stream):
            cpu = tokens.to("cpu", non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        default.wait_stream(self.stream)                       # next replay overwrites what this reads
        prev, self.pending = self.pending, (cpu, ev, list(seqs))
        return prev

    def drain(self) -> tuple | None:
        prev, self.pending = self.pending, None
        return prev


class Runner:
    """Drives generation as a packed running batch over fixed slots ``[0, max_num_seqs)``."""

    def __init__(self, slot_table, page_table, scheduler, model, *, decode_attn_wrappers,
                 cuda_graphs, sampling_generator, device, dims, prefill_wrapper,
                 prefill_ragged_wrapper, packed_kv=None):
        self.slot_table = slot_table
        self.page_table = page_table
        self.scheduler = scheduler
        self.model = model
        self.decode_wrappers = decode_attn_wrappers
        self.prefill_wrapper = prefill_wrapper
        # Prefill rows that read their current chunk from the layer's own bf16 K/V.
        self.prefill_ragged_wrapper = prefill_ragged_wrapper

        self.cuda_graphs = cuda_graphs
        self.sampling_generator = sampling_generator
        self.device = device
        self.dims = dims
        # Widths already fully planned once; later plans take the sync-free fast path.
        self.plan_warmed: set[int] = set()

        max_seqs = slot_table.max_num_seqs
        self.capture_sizes = sorted(self.decode_wrappers)
        self.buffers = StepBuffers.alloc(max_seqs, device)
        # PackedKVPools on a sub-byte KV rung, else None.
        self.packed_kv = packed_kv
        self.plan_kv_splits = None
        self.decode_kv_plans: dict[int, PackedKVPlan] = {}
        if packed_kv is not None:
            # A band rung reserves one extra split slot per sequence for the side kernel's partial.
            self.plan_kv_splits = functools.partial(
                plan_decode_splits, side_slots=side_slot_count(packed_kv.spec))
            # Graph widths never run together and partials die at each layer's merge, so every
            # width shares one backing workspace viewed at its own shape.
            max_decode_batch = max(self.decode_wrappers)
            decode_split_workspace = self.plan_kv_splits(
                max_decode_batch, dims.num_qo_heads, dims.num_kv_heads, dims.head_dim, device)
            for size in self.decode_wrappers:
                partial_out, partial_lse, split_plan = view_decode_splits(
                    decode_split_workspace, size, max_decode_batch,
                    side_slot_count(packed_kv.spec))
                band = None
                if packed_kv.band_width:
                    # A captured step's batch position is its slot, so the side rows are the
                    # identity and the buffers can be baked into the graph.
                    band = alloc_band_plan(
                        torch.arange(size, dtype=torch.int32, device=device), packed_kv.write_slots,
                        size * page_table.max_num_pages_per_request, device)
                # q8 query grid, computed once per layer instead of per decode CTA; baked with the graph.
                q8_query, q8_natural = alloc_q8_snap(size, dims.num_qo_heads, dims.head_dim, device)
                self.decode_kv_plans[size] = PackedKVPlan(
                    dims.attn_sm_scale,
                    kv_indptr=page_table.paged_kv_indptr, kv_indices=page_table.paged_kv_indices,
                    kv_last_page_len=page_table.paged_kv_last_page_len,
                    partial_out=partial_out, partial_lse=partial_lse,
                    split_plan=split_plan, band=band,
                    q8_query=q8_query, q8_query_natural=q8_natural)
        # Sampled tokens are read back one step late so the host read hides behind the next forward.
        self.async_output = AsyncOutput(stream=torch.cuda.Stream(device=device))
        # Host staging is reused at depth 1 and consumed by async H2D copies: each step waits on this
        # before its first staging write and records it once its staging H2Ds are enqueued.
        self.staging_event = torch.cuda.Event()
        self.eos_set: set[int] = set()

        self.outputs = OutputSlots.alloc(max_seqs, device)
        # Pinned so refresh_mirrors' H2D copies stay asynchronous.
        self.mirror_ptrs_pin = torch.zeros(max_seqs, dtype=torch.int64, pin_memory=True)
        self.mirror_lp_ptrs_pin = torch.zeros(max_seqs, dtype=torch.int64, pin_memory=True)
        self.mirror_curpos_pin = torch.zeros(max_seqs, dtype=torch.int32, pin_memory=True)
        self.decode_kv = DecodeKvLens.alloc(max_seqs, device)
        self.mixed = MixedStepPlan.alloc(max_seqs, device, dims.max_pages_per_req)
        self.ones = torch.ones(max_seqs, dtype=torch.int32, device=device)
        self.ones_cpu = torch.ones(max_seqs, dtype=torch.int32, device="cpu")
        # Every capture width copies its outputs into the same prefix, so one pair serves all graphs.
        self.graph_argmax = torch.empty(max_seqs, dtype=torch.int64, device=device)
        self.graph_logits = None    # sized at the first warmup forward, once the vocab is known

    def run(
        self,
        seqs: list[Sequence],
        params: SamplingParams,
        stop_condition: Callable[[list[Sequence]], bool] | None = None,
    ) -> list[Sequence]:
        """Generate every sequence until it stops or ``stop_condition(completed)`` fires.
        On an early stop the rest turn PARTIAL; completions landing in the final resolve count as COMPLETE."""
        self.scheduler.reset(seqs)
        self.eos_set = self.resolve_eos_ids(params)
        stopped = False
        while not self.scheduler.loop_done(self.slot_table):
            if stop_condition is not None and stop_condition(self.scheduler.completed):
                stopped = True
                break
            sched = self.scheduler.schedule_step(self.slot_table)
            if not sched.all_decode and self.async_output.pending is not None:
                # A mixed step reshuffles slots, so resolve the carried decode pending first, then
                # re-decide against the post-resolve layout.
                self.resolve_pending(self.async_output.drain())
                sched = self.scheduler.schedule_step(self.slot_table)
            if sched.preempt_slots:                          # evict before admit so freed pages are reusable
                self.apply_preempt(sched.preempt_slots)
            if sched.admit_seqs:
                # A slot used as cudagraph padding holds cachelen 1; uncleared, the prompt would prefill
                # at offset 1 (wrong RoPE position and KV offset).
                self.page_table.clear_slots(sched.admit_slots)
                self.slot_table.admit(sched.admit_seqs, sched.admit_slots)
                for seq in sched.admit_seqs:
                    seq.status = Status.PREFILL
                self.scheduler.drop_admitted(sched.admit_seqs)
                self.refresh_mirrors(self.slot_table.n_active)
            self.step(sched, params)
        self.resolve_pending(self.async_output.drain())
        if stopped:
            self._finalize_partial(seqs)
        return self.scheduler.completed

    def _finalize_partial(self, seqs: list[Sequence]) -> None:
        """Evict every active slot without recording it finished, and mark non-COMPLETE sequences PARTIAL.
        Must run after the final ``resolve_pending``, which may still finish sequences."""
        self.staging_event.synchronize()   # same pinned-source race as _condense_finished
        st = self.slot_table
        n = st.n_active
        if n:
            perm = self.scheduler.finish_perm(n, list(range(n)))
            st.condense(perm)
            self.page_table.condense(perm)
            self.condense_packed_kv(perm)
            self.refresh_mirrors(st.n_active)
        for seq in seqs:
            if seq.status is not Status.COMPLETE:
                seq.status = Status.PARTIAL

    def apply_preempt(self, preempt_slots: list[int]) -> None:
        """Evict the chosen slots to free KV pages; each victim requeues to re-prefill prompt + generated.
        Survivors are compacted with the same perm on both tables, as a finish does."""
        self.staging_event.synchronize()   # same pinned-source race as _condense_finished
        st, pt = self.slot_table, self.page_table
        n = st.n_active
        for slot in preempt_slots:
            seq = st.seqs[slot]
            seq.reset_for_recompute()
            self.scheduler.requeue_preempted(seq)
        perm = self.scheduler.finish_perm(n, sorted(preempt_slots))
        st.condense(perm)
        pt.condense(perm)
        self.condense_packed_kv(perm)
        self.refresh_mirrors(self.slot_table.n_active)

    def step(self, sched: StepSchedule, params: SamplingParams) -> None:
        if sched.all_decode:
            self.decode_cudagraph_step(params)
        else:
            self.mixed_eager_step(sched, params)

    def decode_cudagraph_step(self, params: SamplingParams) -> None:
        """Uniform-decode step: replay the captured graph at the bucket-padded width."""
        st = self.slot_table
        dec = self.decode_kv
        self.staging_event.synchronize()                 # staging-lead bound (see __init__)
        n = st.n_active
        s = self.graph_size(n)
        reconfigure = dec.layout != (n, s)
        self.prepare_decode(n, s, reconfigure)
        if reconfigure:
            dec.insert_lens.zero_()
            dec.insert_lens[:n] = 1
            dec.insert_lens_cpu.zero_()
            dec.insert_lens_cpu[:n] = 1
            dec.layout = (n, s)
        if s > n:
            # Padding slots stay at cachelen 1 (grow only while empty), so they never take a page the
            # running-set budget did not reserve.
            pad_empty = self.page_table.cachelens_cpu[n:s] == 0
            dec.insert_lens_cpu[n:s] = pad_empty.to(torch.int32)
            # Async from pinned memory is safe: the next rewrite waits on staging_event.
            dec.insert_lens[n:s].copy_(dec.insert_lens_cpu[n:s], non_blocking=True)
        self.page_table.insert_kv_decode(dec.insert_lens, dec_lens_cpu=dec.insert_lens_cpu, width=s)
        next_argmax, logits = self.replay(n)
        lp = None
        if params.temperature <= 0:
            sampled = next_argmax[:n]
        elif params.return_logprobs:
            sampled, lp = sample_tokens_logprobs(logits[:n], params, self.sampling_generator)
            sampled = sampled.view(-1)
        else:
            sampled = sample_tokens(logits[:n], params, self.sampling_generator).view(-1)
        st.last_token[:n].copy_(sampled)
        self._commit_outputs(n, sampled, lp)
        budget_finished = st.advance_decode()
        if self.eos_set:
            # enqueue returns the previous step's pending, whose sync overlaps this step's forward;
            # resolving it cuts each EOS'd seq's post-EOS token.
            prev = self.async_output.enqueue(sampled, st.seqs[:n])
            self.resolve_pending(prev, overrun_generated=True)
        # Budget finish is CPU-only and immediate, so a seq at its cap never decodes past it.
        self._finish_budget(budget_finished)

    def mixed_eager_step(self, sched: StepSchedule, params: SamplingParams) -> None:
        """Eager varlen step: decode rows and prefill chunk rows in one forward.
        Only producing rows (decode, or a prefill finishing its prompt) are sampled."""
        st, pt = self.slot_table, self.page_table
        mx = self.mixed
        self.staging_event.synchronize()                 # staging-lead bound (see __init__)
        n_active = st.n_active
        scheduled = [i for i in range(n_active) if sched.num_scheduled[i] > 0]
        rows = self.build_mixed_rows(scheduled, sched.num_scheduled)
        scheduled = rows["slots"]                        # the packed rung orders its decode rows last

        mx.insert_lens.zero_()
        mx.insert_lens_cpu.zero_()
        for i in scheduled:
            mx.insert_lens[i] = sched.num_scheduled[i]
            mx.insert_lens_cpu[i] = sched.num_scheduled[i]
        pt.insert_kv(mx.insert_lens, dec_lens_cpu=mx.insert_lens_cpu)   # write-before-read
        self.staging_event.record()                      # slot_pages H2D enqueued (see __init__)

        logits = self.mixed_forward(rows)
        # Must run even when no row produces, or an all-mid-prefill step never drains the prompt.
        producing = set(rows["producing_slots"])
        for i in scheduled:
            if i not in producing:
                st.seqs[i].num_prefilled_tokens += sched.num_scheduled[i]
        sampled = lp = None
        if rows["producing_slots"]:
            if params.temperature <= 0:
                sampled = logits.argmax(dim=-1)
            elif params.return_logprobs:
                sampled, lp = sample_tokens_logprobs(logits, params, self.sampling_generator)
                sampled = sampled.view(-1)
            else:
                sampled = sample_tokens(logits, params, self.sampling_generator).view(-1)
        if sampled is None:
            self.refresh_mirrors(self.slot_table.n_active)
            return
        finished = self._commit_mixed(rows["producing_slots"], sampled, lp)
        if finished:
            self._condense_finished(finished)
        else:
            self.refresh_mirrors(st.n_active)

    def build_mixed_rows(self, scheduled: list[int], num_scheduled: list[int]) -> dict:
        """Row layout of the mixed varlen batch, computed from CPU mirrors only.
        ``producing_rows`` holds each producing slot's last row. The packed decode kernel addresses a
        step's decode rows as one trailing group, so on a packed rung they go last."""
        st, pt = self.slot_table, self.page_table
        packed = self.packed_kv is not None
        if packed:
            scheduled = sorted(scheduled, key=lambda i: st.seqs[i].status == Status.DECODE)
        n_decode = sum(1 for i in scheduled if st.seqs[i].status == Status.DECODE)
        n_prefill = len(scheduled) - n_decode if packed else len(scheduled)
        cachelens = pt.cachelens_cpu.tolist()
        input_slices: list[Tensor] = []
        positions: list[int] = []
        kv_batch_indices: list[int] = []
        qo_indptr = [0]
        producing_rows: list[int] = []
        producing_slots: list[int] = []
        row = 0
        for i in scheduled:
            seq = st.seqs[i]
            c = num_scheduled[i]
            base = cachelens[i]
            if seq.status == Status.DECODE:
                input_slices.append(seq.content[seq.cur_pos:seq.cur_pos + 1])
                producing = True
            else:
                p0 = seq.num_prefilled_tokens
                input_slices.append(seq.content[p0:p0 + c])
                producing = (p0 + c == seq.prompt_len)
            positions.extend(range(base, base + c))
            kv_batch_indices.extend([i] * c)
            row += c
            qo_indptr.append(row)
            if producing:
                producing_rows.append(row - 1)
                producing_slots.append(i)
        return {
            "slots": scheduled,
            "n_prefill": n_prefill,
            "first_decode_row": qo_indptr[len(scheduled) - n_decode] if packed else row,
            "input_slices": input_slices,
            "positions": positions,
            "kv_batch_indices": kv_batch_indices,
            "qo_indptr": qo_indptr,
            "producing_rows": producing_rows,
            "producing_slots": producing_slots,
        }

    def mixed_forward(self, rows: dict) -> Tensor:
        """One varlen forward over the scheduled rows, returning logits for the producing rows only.
        Reuses the captured decode's compiled artifact (dim 0 dynamic), so no second trace fires."""
        scheduled = rows["slots"]
        dev = self.device
        input_ids = torch.cat(rows["input_slices"]).to(dev, dtype=torch.int64)
        positions = torch.tensor(rows["positions"], dtype=torch.int64, device=dev)
        kv_positions = positions.to(torch.int32)             # KV position == RoPE position
        kv_batch_indices = torch.tensor(rows["kv_batch_indices"], dtype=torch.int32, device=dev)
        qo_indptr = torch.tensor(rows["qo_indptr"], dtype=torch.int32, device=dev)
        producing_rows = torch.tensor(rows["producing_rows"], dtype=torch.int64, device=dev)

        n_prefill = rows["n_prefill"]
        # Pre-append prefix length; the page table already holds P + C at this point.
        qo, pos = rows["qo_indptr"], rows["positions"]
        prefix_lens = [pos[qo[i]] for i in range(n_prefill)]
        with self._mixed_context(scheduled, n_prefill, rows["first_decode_row"], qo_indptr,
                                 kv_positions, kv_batch_indices, prefix_lens) as ctx, \
                torch.inference_mode():
            self.publish_kv_split_plan(ctx.packed_kv, len(scheduled) - n_prefill)
            # At max_num_seqs == 1 the capture traced compiled_forward at width 1 (mark_dynamic no-ops
            # there), so prefill takes the eager forward.
            fwd = self.model.compiled_forward if self.slot_table.max_num_seqs >= 2 else self.model.forward
            hidden = fwd(input_ids=input_ids, position_ids=positions)
            return self.model.compute_logits(hidden[producing_rows])

    def _commit_mixed(self, producing_slots: list[int], sampled: Tensor,
                     logprobs: Tensor | None = None) -> list[int]:
        """Commit the producing slots' sampled tokens and return the finished slot indices.
        ``cur_pos`` counts from ``orig_prompt_len``; a recompute re-prefill already grew ``prompt_len``."""
        st = self.slot_table
        sampled_cpu = sampled.to(torch.int32, copy=True).cpu().tolist()

        last_slots = torch.tensor(producing_slots, dtype=torch.int64, device=self.device)
        st.last_token[last_slots] = sampled.to(torch.int64)

        finished: list[int] = []
        for j, i in enumerate(producing_slots):
            seq = st.seqs[i]
            tok = sampled_cpu[j]
            if seq.status == Status.DECODE:
                seq.num_generated_tokens += 1
                seq.cur_pos = seq.orig_prompt_len + seq.num_generated_tokens - 1
                seq.content[seq.cur_pos] = tok
            else:
                seq.num_prefilled_tokens = seq.prompt_len
                seq.status = Status.DECODE
                seq.num_generated_tokens += 1                 # 0->1 fresh, G->G+1 recompute resume
                seq.cur_pos = seq.orig_prompt_len + seq.num_generated_tokens - 1
                seq.content[seq.cur_pos] = tok
            if logprobs is not None:
                seq.token_logprobs[seq.cur_pos] = logprobs[j]
            if self._is_finished(seq, tok, self.eos_set):
                finished.append(i)
        return finished

    def _is_finished(self, seq: Sequence, tok: int, eos_set: set[int]) -> bool:
        if eos_set and tok in eos_set:
            return True
        return (
            seq.num_generated_tokens >= seq.max_gen_len
            or seq.orig_prompt_len + seq.num_generated_tokens >= seq.max_seq_len
        )

    def graph_size(self, n: int) -> int:
        for s in self.capture_sizes:
            if s >= n:
                return s
        return self.capture_sizes[-1]

    def graph_key(self, size: int) -> str:
        return f"step_{size}"

    def prepare_decode(self, n: int, s: int, reconfigure: bool) -> None:
        """Stage the padded decode step's inputs over ``[0, s)``.
        Padding rows ``[n, s)`` get in-bounds values that touch only their own pages."""
        b, st, pt = self.buffers, self.slot_table, self.page_table
        b.input_ids[:n].copy_(st.last_token[:n])
        # Decode position == pre-insert cachelen; this runs before insert_kv.
        cl = pt.cachelens
        b.kv_positions[:n].copy_(cl[:n])
        b.positions[:n].copy_(cl[:n].to(torch.int64))
        if s > n:
            # Padding rows sit at their own cachelen so the +1 append stays in bounds; paged attention
            # isolates them from the active rows.
            if reconfigure:
                b.input_ids[n:s].zero_()
            pad = pt.cachelens[n:s]
            b.positions[n:s].copy_(pad.to(torch.int64))
            b.kv_positions[n:s].copy_(pad)

    def context(self, wrapper, s: int):
        """Forward context sharing one decode wrapper and append metadata across layers, at width ``s``."""
        pt, buf = self.page_table, self.buffers
        append = AppendMetadata(
            kv_indptr=pt.paged_kv_indptr,
            kv_indices=pt.paged_kv_indices,
            kv_last_page_len=pt.paged_kv_last_page_len,
            batch_indices=buf.kv_batch_indices[:s],
            positions=buf.kv_positions[:s],
        )
        layers = self.model.static_forward_context
        return set_forward_context(
            layers,
            {ln: wrapper for ln in layers},
            {ln: append for ln in layers},
            packed_kv=self.decode_kv_plans.get(s),
        )

    def publish_kv_split_plan(self, plan: PackedKVPlan | None, batch: int) -> None:
        """Publish this step's decode split plan (and band truncation) before the layers read it.
        Capture-safe: every extent comes off the device CSR this step's KV insert already grew."""
        if plan is None or plan.split_plan is None:
            return
        csr = plan
        if plan.band is not None:
            # The sink and window belong to the side kernel and the split plan is sized on the
            # truncated CSR that remains, so the truncation must come first.
            csr, spec = plan.band, self.packed_kv.spec
            common = (plan.kv_indptr, plan.kv_indices, plan.kv_last_page_len, batch,
                      self.dims.page_size, spec.sink, spec.window,
                      csr.kv_indptr, csr.kv_indices, csr.kv_last_page_len, csr.end)
            band_publish(*common, csr.cold_end, csr.active)
        publish_decode_split_plan(csr.kv_indptr, csr.kv_last_page_len, plan.partial_out,
                                  plan.split_plan, batch, self.dims.page_size,
                                  side_slots=side_slot_count(self.packed_kv.spec))

    def capture_decode_graphs(self) -> None:
        """Capture one decode graph per capture width over a dummy 1-token-per-slot KV state, then clear it.
        Warm-up runs largest-first so the one-time compile happens outside any capture with dim 0 symbolic."""
        b, pt = self.buffers, self.page_table
        max_seqs = self.slot_table.max_num_seqs
        pt.clear_metadata()
        pt.insert_kv(self.ones[:max_seqs], dec_lens_cpu=self.ones_cpu[:max_seqs])
        b.input_ids.zero_()
        b.positions.zero_()
        b.kv_positions.zero_()
        b.kv_batch_indices[:max_seqs].copy_(
            torch.arange(max_seqs, dtype=b.kv_batch_indices.dtype, device=self.device))
        for s in sorted(self.capture_sizes, reverse=True):
            self.plan_decode(self.decode_wrappers[s], s)
            with self.context(self.decode_wrappers[s], s) as ctx, torch.inference_mode():
                self.publish_kv_split_plan(ctx.packed_kv, s)
                self.model.compiled_forward(
                    input_ids=b.input_ids[:s],
                    position_ids=b.positions[:s],
                )
        torch.cuda.synchronize()
        for s in self.capture_sizes:
            self.plan_decode(self.decode_wrappers[s], s)
            self.capture_graph(s)
        pt.clear_metadata()

    def capture_graph(self, size: int) -> None:
        """Capture ``compiled_forward + compute_logits + argmax`` at width ``size`` -> ``(argmax, logits)``."""
        wrapper, buf = self.decode_wrappers[size], self.buffers

        def step_forward():
            with self.context(wrapper, size) as ctx, torch.inference_mode():
                self.publish_kv_split_plan(ctx.packed_kv, size)
                hidden = self.model.compiled_forward(
                    input_ids=buf.input_ids[:size],
                    position_ids=buf.positions[:size],
                )
                logits = self.model.compute_logits(hidden)
                if self.graph_logits is None:
                    # First warmup call, outside capture.
                    self.graph_logits = torch.empty(
                        self.graph_argmax.shape[0], logits.shape[-1],
                        dtype=logits.dtype, device=logits.device)
                self.graph_logits[:size].copy_(logits)
                self.graph_argmax[:size].copy_(logits.argmax(dim=-1))
                return self.graph_argmax[:size], self.graph_logits[:size]

        self.cuda_graphs.capture(self.graph_key(size), step_forward)

    def replay(self, n: int):
        """Plan the decode wrapper outside the graph, then replay the graph for ``n`` active slots."""
        s = self.graph_size(n)
        self.plan_decode(self.decode_wrappers[s], s)
        self.staging_event.record()      # staging H2Ds enqueued; the next step's staging gates on this
        return self.cuda_graphs.replay(self.graph_key(s))

    def _commit_outputs(self, n: int, sampled: Tensor, logprobs: Tensor | None = None) -> None:
        """Scatter sampled tokens (and logprobs) into each active ``Sequence`` at ``cur_pos + 1``.
        Logprobs reuse the int32 scatter through a float32 bitcast."""
        b, out = self.buffers, self.outputs
        if logprobs is not None:
            scatter_decode_tokens(
                content_ptrs=out.logprob_ptrs[:n],
                cur_pos=out.cur_positions[:n],
                tokens=logprobs.to(torch.float32).view(torch.int32),
                active=out.active_mask[:n],
            )
        b.next_tokens_i32[:n].copy_(sampled.to(torch.int32))
        scatter_decode_tokens(
            content_ptrs=out.content_ptrs[:n],
            cur_pos=out.cur_positions[:n],
            tokens=b.next_tokens_i32[:n],
            active=out.active_mask[:n],
        )
        out.cur_positions[:n].add_(out.active_mask[:n])

    def _finish_budget(self, budget_finished: list[Sequence]) -> None:
        """Condense out the seqs ``advance_decode`` flagged at their length cap.
        Slots are re-found by identity since the resolve may have condensed; seqs it finished are skipped."""
        if not budget_finished:
            return
        st = self.slot_table
        slot_of = {id(st.seqs[i]): i for i in range(st.n_active)}
        finished = [slot for seq in budget_finished if (slot := slot_of.get(id(seq))) is not None]
        self._condense_finished(finished)

    def resolve_pending(self, pending: tuple | None, *, overrun_generated: bool = False) -> None:
        """Finish every seq whose pending token is EOS, matched by identity since slots may have moved.
        With ``overrun_generated`` the step already decoded one post-EOS token, which is cut."""
        if pending is None:
            return
        cpu_tokens, event, seqs = pending
        event.synchronize()
        toks = cpu_tokens.tolist()                        # already on host; not a sync
        st = self.slot_table
        slot_of = {id(st.seqs[i]): i for i in range(st.n_active)}
        finished: list[int] = []
        for j, (seq, tok) in enumerate(zip(seqs, toks)):
            if seq.status is not Status.DECODE or tok not in self.eos_set:
                continue
            slot = slot_of.get(id(seq))
            if slot is None:
                continue
            if overrun_generated:
                seq.num_generated_tokens -= 1
                seq.cur_pos = seq.orig_prompt_len + seq.num_generated_tokens - 1
            finished.append(slot)
        self._condense_finished(finished)

    def _condense_finished(self, finished: list[int]) -> None:
        """Record the finished slots COMPLETE and swap-remove them with the same perm on both tables."""
        if not finished:
            return
        # The condense rewrites pinned slot_pages_cpu that this step's async H2D may still be reading.
        self.staging_event.synchronize()
        st = self.slot_table
        finished = sorted(set(finished))
        perm = self.scheduler.finish_perm(st.n_active, finished)
        finished_seqs = [st.seqs[i] for i in finished]
        self.scheduler.record_finished(finished_seqs)
        st.condense(perm)
        self.page_table.condense(perm)
        self.condense_packed_kv(perm)
        self.refresh_mirrors(st.n_active)

    def condense_packed_kv(self, perm: list[int]) -> None:
        """Carry the band's per-slot side rows through a swap-remove; no-op off a band rung."""
        if self.packed_kv is not None:
            self.packed_kv.condense_side(perm)

    def plan_decode(self, wrapper, s: int) -> None:
        """Plan the width-``s`` decode wrapper: full plan the first time, sync-free CPU-mirror replan after."""
        if self.packed_kv is not None:
            # The packed decode kernel reads the device CSR itself; this wrapper is never run.
            return
        d = self.dims
        fast_plan_decode(
            wrapper, self.page_table, s,
            num_qo_heads=d.num_qo_heads, num_kv_heads=d.num_kv_heads,
            head_dim=d.head_dim, page_size=d.page_size, dtype=d.dtype, kv_dtype=d.kv_dtype,
            sm_scale=d.attn_sm_scale, first=s not in self.plan_warmed,
        )
        self.plan_warmed.add(s)

    def _plan_mixed_prefill(self, scheduled: list[int], n_prefill: int, qo_indptr: Tensor) -> None:
        """Plan the prefill wrapper over the first ``n_prefill`` slots, on a compact CSR in private buffers
        (never the graph-bound page-table ones) that spans every scheduled slot."""
        pt, mx, dims = self.page_table, self.mixed, self.dims
        k = len(scheduled)
        slot_ids = torch.tensor(scheduled, dtype=torch.int32, device=self.device)
        mx.plan_num_pages[:k].copy_(pt.num_allocated_pages[slot_ids.to(torch.int64)])
        mx.plan_indptr.zero_()
        pt.build_selected_indices(
            slot_ids=slot_ids,
            num_pages=mx.plan_num_pages[:k],
            paged_kv_indptr=mx.plan_indptr[:k + 1],
            paged_kv_indices=mx.plan_indices,
            slot_pages=pt.slot_pages,
            max_pages_per_req=dims.max_pages_per_req,
        )
        if n_prefill == 0:
            return                       # a preempt or a page-starved chunk leaves only decode rows
        self.prefill_wrapper.plan(
            qo_indptr=qo_indptr[: n_prefill + 1],
            paged_kv_indptr=mx.plan_indptr[: n_prefill + 1],
            paged_kv_indices=mx.plan_indices,
            paged_kv_last_page_len=pt.paged_kv_last_page_len[
                slot_ids[:n_prefill].to(torch.int64)],
            num_qo_heads=dims.num_qo_heads,
            num_kv_heads=dims.num_kv_heads,
            head_dim_qk=dims.head_dim,
            page_size=dims.page_size,
            causal=True,
            q_data_type=dims.dtype,
            kv_data_type=dims.kv_dtype,
        )

    def _mixed_context(self, scheduled: list[int], n_prefill: int, first_decode_row: int,
                      qo_indptr: Tensor, kv_positions: Tensor, kv_batch_indices: Tensor,
                      prefix_lens: list[int]):
        """Plan the step's prefill attention and return the mixed step's forward context."""
        pt = self.page_table
        raw_prefill = None
        if self.packed_kv is not None and n_prefill > 0:
            raw_prefill = self._plan_ragged_prefill(scheduled, n_prefill, qo_indptr, prefix_lens)
        else:
            self._plan_mixed_prefill(scheduled, n_prefill, qo_indptr)
        append = AppendMetadata(
            kv_indptr=pt.paged_kv_indptr,
            kv_indices=pt.paged_kv_indices,
            kv_last_page_len=pt.paged_kv_last_page_len,
            batch_indices=kv_batch_indices,
            positions=kv_positions,
        )
        layers = self.model.static_forward_context
        # None when the raw arm ran: the paged wrapper still holds a stale plan, so a reader must fail
        # loudly rather than attend over it.
        wrapper = None if raw_prefill is not None else self.prefill_wrapper
        return set_forward_context(
            layers,
            {ln: wrapper for ln in layers},
            {ln: append for ln in layers},
            packed_kv=self._mixed_packed_plan(scheduled, n_prefill, first_decode_row, raw_prefill),
        )

    def _plan_ragged_prefill(self, scheduled: list[int], n_prefill: int, qo_indptr: Tensor,
                             prefix_lens: list[int]) -> RawPrefillPlan:
        """Plan the ragged wrapper over the prefill rows (KV extent ``P + C``, query extent ``C``).
        The compact page CSR is still gathered because the decode group reads its tail."""
        pt, mx, dims = self.page_table, self.mixed, self.dims
        k = len(scheduled)
        slot_ids = torch.tensor(scheduled, dtype=torch.int32, device=self.device)
        mx.plan_num_pages[:k].copy_(pt.num_allocated_pages[slot_ids.to(torch.int64)])
        mx.plan_indptr.zero_()
        pt.build_selected_indices(
            slot_ids=slot_ids, num_pages=mx.plan_num_pages[:k],
            paged_kv_indptr=mx.plan_indptr[:k + 1], paged_kv_indices=mx.plan_indices,
            slot_pages=pt.slot_pages, max_pages_per_req=dims.max_pages_per_req)

        chunks = [qo_indptr[i + 1] - qo_indptr[i] for i in range(n_prefill)]
        kv_indptr = torch.tensor(
            list(accumulate((p + c for p, c in zip(prefix_lens, chunks)), initial=0)),
            dtype=torch.int32, device=self.device)
        self.prefill_ragged_wrapper.plan(
            qo_indptr[: n_prefill + 1], kv_indptr, dims.num_qo_heads, dims.num_kv_heads,
            dims.head_dim, causal=True, q_data_type=dims.dtype, kv_data_type=dims.dtype)
        # With no prefix anywhere the layer's own K/V is already the operand, so no staging is needed.
        key, value = (self._raw_prefill_staging(sum(prefix_lens) + sum(chunks))
                      if any(prefix_lens) else (None, None))
        plan = RawPrefillPlan(
            wrapper=self.prefill_ragged_wrapper, kv_indptr=kv_indptr,
            qo_indptr=qo_indptr[: n_prefill + 1],
            prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32, device=self.device),
            page_indptr=mx.plan_indptr[: n_prefill + 1], page_indices=mx.plan_indices,
            slots=torch.tensor(scheduled[:n_prefill], dtype=torch.int32, device=self.device),
            key=key, value=value)
        return plan

    def _raw_prefill_staging(self, positions: int) -> tuple[Tensor, Tensor]:
        """The step's assembled K and V, as two halves of the packed pools' scratch arena.
        One arena serves every layer: layers run in sequence and each overwrites what the last read."""
        scratch = self.packed_kv.scratch.view(-1, self.dims.num_kv_heads, self.dims.head_dim)
        capacity = scratch.shape[0] // 2
        if positions > capacity:
            raise RuntimeError(
                f"mixed step's prefill group assembles {positions} KV positions over a staging "
                f"arena of {capacity} ({self.packed_kv.scratch.shape[0]} scratch pages)")
        return scratch[:positions], scratch[capacity: capacity + positions]

    def _mixed_packed_plan(self, scheduled: list[int], n_prefill: int, first_decode_row: int,
                           raw_prefill: RawPrefillPlan | None) -> PackedKVPlan | None:
        """This step's plan over the packed pools; the decode group reads the tail of the compact CSR,
        so its indptr is not zero-based."""
        if self.packed_kv is None:
            return None
        d, mx = self.dims, self.mixed
        allocated = self.page_table.num_allocated_pages_cpu.numpy()
        partial_out = partial_lse = split_plan = kv_last_page_len = band = None
        q8_query = q8_natural = None
        n_decode = len(scheduled) - n_prefill
        if n_decode:
            partial_out, partial_lse, split_plan = self.plan_kv_splits(
                n_decode, d.num_qo_heads, d.num_kv_heads, d.head_dim, self.device)
            decode_slots = torch.tensor(scheduled[n_prefill:], dtype=torch.int64,
                                        device=self.device)
            kv_last_page_len = self.page_table.paged_kv_last_page_len[decode_slots]
            q8_query, q8_natural = alloc_q8_snap(n_decode, d.num_qo_heads, d.head_dim, self.device)
        if self.packed_kv.band_width:
            band = self._mixed_band_plan(scheduled, n_prefill, allocated)
        return PackedKVPlan(
            d.attn_sm_scale, first_decode_row=first_decode_row,
            kv_indptr=mx.plan_indptr[n_prefill: len(scheduled) + 1],
            kv_indices=mx.plan_indices, kv_last_page_len=kv_last_page_len,
            partial_out=partial_out, partial_lse=partial_lse, split_plan=split_plan,
            band=band, q8_query=q8_query, q8_query_natural=q8_natural, raw_prefill=raw_prefill)

    def _mixed_band_plan(self, scheduled: list[int], n_prefill: int,
                         allocated: np.ndarray) -> KVBandPlan:
        """Band buffers for one eager mixed step; ``slots`` is the decode tail of the scheduled slots."""
        decode_slots = scheduled[n_prefill:]
        return alloc_band_plan(
            torch.tensor(decode_slots, dtype=torch.int32, device=self.device),
            self.packed_kv.write_slots, int(allocated[decode_slots].sum()), self.device)

    def refresh_mirrors(self, n: int) -> None:
        """Refresh the commit mirrors of the active prefix ``[0, n)`` from the SlotTable.
        Called only on membership or state change; ``_commit_outputs`` advances cur_positions in between."""
        st, out = self.slot_table, self.outputs
        ptrs = self.mirror_ptrs_pin.numpy()
        lp_ptrs = self.mirror_lp_ptrs_pin.numpy()
        curpos = self.mirror_curpos_pin.numpy()
        for i in range(n):
            seq = st.seqs[i]
            ptrs[i] = seq.content.data_ptr()
            lp_ptrs[i] = seq.token_logprobs.data_ptr()
            curpos[i] = seq.cur_pos
        out.content_ptrs[:n].copy_(self.mirror_ptrs_pin[:n], non_blocking=True)
        out.logprob_ptrs[:n].copy_(self.mirror_lp_ptrs_pin[:n], non_blocking=True)
        out.cur_positions[:n].copy_(self.mirror_curpos_pin[:n], non_blocking=True)
        out.active_mask[:n].fill_(1)
        self.decode_kv.layout = None      # force a full decode reconfigure next step

    def resolve_eos_ids(self, params: SamplingParams) -> set[int]:
        """Stop-token set; negative ids are the no-stop sentinel (dropped)."""
        ids = (params.eos_token_id, *(params.stop_token_ids or ()))
        return {int(tid) for tid in ids if tid is not None and int(tid) >= 0}
