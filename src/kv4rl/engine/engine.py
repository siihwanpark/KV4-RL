"""Paged-KV continuous-batching inference engine: owns the resources the Runner's loop drives."""

from __future__ import annotations

import contextlib
import gc
import math
import os
from collections.abc import Iterable
from typing import Any, Callable

import flashinfer
import numpy as np
import torch
from torch import Tensor

from kv4rl.logging import get_logger
from kv4rl.quant.rollout import KVQuantSpec, WeightQuantSpec, kv_rung_name

from .base.page_table import PageTable
from .base.sampling import SamplingParams
from .base.scheduler import DEFAULT_MAX_NUM_BATCHED_TOKENS, Scheduler
from .base.sequence import Sequence
from .model import gemm
from .model.transformer import Transformer
from .native.int4_kv import band_ops
from .native.int4_kv import ops as int4_kv_ops
from .quant_plan import UNQUANTIZED, RolloutQuantPlan
from .tensor_parallel.shard_plan import build_qwen3_plan
from .runtime.cuda_graph import CUDAGraphRuntime
from .model.compile import AttentionSplitBackend, raise_recompile_limit
from .runtime.cuda_graph import get_tail_bucket_sizes
from .runtime.packed_kv import PackedKVPools
from .runtime.vmm import KVVMMPool, WeightVMMPool

logger = get_logger(__name__)

# Rank-invariant seed so every TP rank samples identical tokens, whatever the per-rank torch seed.
TP_SAMPLING_SEED = 0x5142B0D

PAGE_SIZE = 16
# FlashInfer workspace; smaller sizes overflow batch_prefill_tmp_v on long prefills.
WORKSPACE_BUFFER_MB = 384


def make_sampling_generator(device: torch.device, seed: int | None = None) -> torch.Generator | None:
    """Private RNG so CUDA-graph capture does not trap the global Philox offset.
    Seeded from ``seed`` when given, else from ``torch.initial_seed()``."""
    if not torch.cuda.is_available() or device.type != "cuda":
        return None
    g = torch.Generator(device=device)
    base = torch.initial_seed() if seed is None else seed
    g.manual_seed(int(base % (1 << 63)))
    return g


def validate_position_window(hf_config, max_seq_len: int) -> None:
    """Raise when ``max_seq_len`` exceeds the position window (scaled by YaRN ``rope_scaling``);
    past it the compiled forward device-asserts on a RoPE index."""
    window = getattr(hf_config, "max_position_embeddings", None)
    if window is None:
        return
    scaling = getattr(hf_config, "rope_scaling", None)
    if isinstance(scaling, dict) and "factor" in scaling:
        orig = scaling.get("original_max_position_embeddings", window)
        window = max(int(window), int(orig * scaling["factor"]))
    if max_seq_len > window:
        raise ValueError(
            f"max_seq_len {max_seq_len} (prompt + response budget) exceeds the model's "
            f"position window {window} (max_position_embeddings): generation would device-"
            f"assert mid-rollout. Lower max_prompt_length/max_response_length so their sum "
            f"fits, or extend the window with YaRN rope_scaling in the model config."
        )


@contextlib.contextmanager
def _stable_capture_pool():
    """Disable expandable segments during CUDA-graph capture and restore the prior setting on exit.
    A TP capture on expandable segments fails registering its buffers for custom all-reduce IPC."""
    if torch.cuda.get_allocator_backend() != "native":
        yield
        return
    prior_on = "expandable_segments:true" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").lower()
    torch.cuda.synchronize()
    torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
    try:
        yield
    finally:
        torch.cuda.synchronize()
        torch._C._accelerator_setAllocatorSettings(f"expandable_segments:{prior_on}")


def _kv_pool_dtype(model_dtype: torch.dtype, kv_quant: KVQuantSpec | None) -> torch.dtype:
    """KV pool element type every FlashInfer plan names; raises for a rung no paged kernel serves."""
    if kv_quant is None:
        return model_dtype
    if kv_quant.bits == 8 and not kv_quant.integer:
        return torch.float8_e4m3fn
    if _kv_packed(kv_quant):
        return torch.bfloat16
    raise NotImplementedError(f"no paged kernel serves kv rung {kv_rung_name(kv_quant)}")


def _kv_packed(kv_quant: KVQuantSpec | None) -> bool:
    """Whether the rung is served out of packed code + meta pools instead of one element-typed pool."""
    # INT8 is packed like INT4 (code + meta pools); FP8 e4m3 is a plain element-typed pool.
    return (kv_quant is not None
            and kv_quant.bits in (4, 8) and kv_quant.integer
            and kv_quant.group == 128 and kv_quant.rotate_k)


def _validate_kv_band(kv_quant: KVQuantSpec | None) -> None:
    """Refuse a band on a path that cannot serve it, before anything is allocated."""
    if kv_quant is None or not kv_quant.banded:
        return
    if kv_quant.sink % PAGE_SIZE:
        raise ValueError(
            f"a band needs sink ({kv_quant.sink}) to be a multiple of page_size ({PAGE_SIZE}): "
            "the decode CSR is truncated by dropping whole sink pages off the front of a sequence")


class Engine:
    """Paged-KV continuous-batching inference engine.
    Lifecycle: ``__init__`` → ``setup()`` → ``generate(...)`` → ``shutdown()``."""

    def __init__(
        self,
        hf_model,
        max_seq_len: int,
        max_gen_len: int,
        max_concurrent_seqs: int,
        num_blocks: int,
        rollout_tp_size: int = 1,
        tp_ctx: Any | None = None,
        # Rollout quantization axes (see ``kv4rl.quant.rollout``); None is bf16.
        kv_quant: KVQuantSpec | None = None,
        weight_quant: WeightQuantSpec | None = None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("Engine requires CUDA")
        validate_position_window(getattr(hf_model, "config", None), max_seq_len)

        self.hf_model = hf_model
        self.max_seq_len = max_seq_len
        self.max_gen_len = max_gen_len
        # max_num_seqs is the slot-table width; num_blocks is the shared KV page budget, set independently.
        self.max_num_seqs = max_concurrent_seqs
        self.num_blocks = num_blocks

        self.device = next(hf_model.parameters()).device
        # Served weights are bf16 even when the trainer's master is fp32.
        self.rollout_tp_size = int(rollout_tp_size)
        self.dtype = torch.bfloat16
        cfg = hf_model.config
        self.num_layers = cfg.num_hidden_layers
        self.num_qo_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = (
            getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
        )

        # The shard plan uses the full config; head counts then shrink to this rank's slice.
        # tp_ctx is None on tp=1.
        self.tp_ctx = tp_ctx
        self.tp_rank = tp_ctx.tp_rank if tp_ctx is not None else 0
        self.shard_plan = build_qwen3_plan(cfg, self.rollout_tp_size)
        assert self.num_qo_heads % self.rollout_tp_size == 0
        assert self.num_kv_heads % self.rollout_tp_size == 0
        self.num_qo_heads //= self.rollout_tp_size
        self.num_kv_heads //= self.rollout_tp_size

        # Load now: the first decode runs inside graph capture, where a JIT build would allocate and sync.
        if _kv_packed(kv_quant):
            int4_kv_ops.load()
        weight_in_scales = None
        if weight_quant is not None and weight_quant.scales is not None:
            weight_in_scales = {name: self.shard_plan.slice_in_features(name, vec, self.tp_rank)
                                for name, vec in weight_quant.scales.items()}
        # The w4a8 stream-K workspace is sized for the widest decode forward, not a prefill chunk.
        self.quant = RolloutQuantPlan(
            kv_quant=kv_quant, kv_dtype=_kv_pool_dtype(self.dtype, kv_quant),
            weight_quant=weight_quant,
            weight_in_scales=weight_in_scales, max_rows=self.max_num_seqs)
        _validate_kv_band(kv_quant)
        self.model = Transformer.from_hf(hf_model, tp_ctx=self.tp_ctx, quant=self.quant)
        self.model.eval()

        # Populated by setup().
        self.setup_complete = False
        self.kv_pool: Tensor | None = None
        self.kv_pool_shape: tuple[int, ...] | None = None
        # VA-preserving physical backing for the KV pool.
        self.kv_vmm: KVVMMPool | None = None
        # Packed rungs use these arenas instead of kv_pool / kv_vmm.
        self.packed_kv: PackedKVPools | None = None
        # VA-preserving arena backing the served weights.
        self.weight_vmm: WeightVMMPool | None = None
        self.page_table: PageTable | None = None
        self.scheduler: Scheduler | None = None
        self.prefill_attn_wrapper = None
        self.prefill_ragged_wrapper = None
        # Built at the end of setup().
        self.slot_table = None
        self.runner = None
        self.sampling_generator: torch.Generator | None = None
        self.workspace_buffer: Tensor | None = None
        self.prefill_ragged_workspace: Tensor | None = None
        # Per-request content/logprob rows and pinned prompt staging, allocated lazily and reused.
        self._seq_content_pool: Tensor | None = None
        self._seq_logprob_pool: Tensor | None = None
        self._prompt_stage_pin: Tensor | None = None
        self._prompt_idx_pin: Tensor | None = None

        self.cuda_graphs: CUDAGraphRuntime | None = None
        # Decode-graph capture grid: one wrapper + graph per bucket size.
        self.tail_bucket_sizes: tuple[int, ...] = ()
        self.decode_attn_wrappers: dict[int, object] = {}
        self.decode_workspace: Tensor | None = None   # shared by every decode wrapper

    @staticmethod
    def profile_kv_budget(
        hf_model,
        tokenizer,
        *,
        max_seq_len: int,
        max_gen_len: int,
        max_num_seqs: int,
        margin: float,
        rollout_tp_size: int = 1,
        tp_ctx: Any | None = None,
        quant: RolloutQuantPlan = UNQUANTIZED,
        max_num_requests: int | None = None,
        offload_actor: Callable[[], None] | None = None,
        reload_actor: Callable[[], None] | None = None,
    ) -> tuple[int, int]:
        """Return ``(max_num_seqs, num_blocks)``: measure a throwaway engine's non-KV peak, give the rest to pages.
        ``max_num_requests`` counts queued requests too, whose rows and prompt upload are reserved."""
        device = next(hf_model.parameters()).device
        mcfg = hf_model.config
        # Size pages by the KV dtype, not the model parameter's, which is fp32 under an fp32 master.
        kv_heads = mcfg.num_key_value_heads // rollout_tp_size
        hdim = getattr(mcfg, "head_dim", None) or (mcfg.hidden_size // mcfg.num_attention_heads)
        model_dtype = torch.bfloat16
        elem = torch.empty((), dtype=_kv_pool_dtype(model_dtype, quant.kv_quant)).element_size()
        side_bytes = 0
        if _kv_packed(quant.kv_quant):
            bytes_per_page = PackedKVPools.bytes_per_page(
                mcfg.num_hidden_layers, PAGE_SIZE, kv_heads, hdim, quant.kv_quant)
            # A cuMem arena like the pool itself, so max_memory_reserved does not see it either.
            side_bytes = PackedKVPools.side_bytes(
                mcfg.num_hidden_layers, max_num_seqs, kv_heads, hdim, quant.kv_quant)
        else:
            bytes_per_page = mcfg.num_hidden_layers * 2 * PAGE_SIZE * kv_heads * hdim * elem
        max_pages = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        full_blocks = max_num_seqs * max_pages

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        # Chunked prefill caps the largest forward at one max-size chunk, so the probe runs exactly that;
        # setup()'s decode-graph capture already forces the decode peak.
        chunk_len = max(1, min(DEFAULT_MAX_NUM_BATCHED_TOKENS, max_seq_len - 8))
        probe_blocks = max_num_seqs + (chunk_len + PAGE_SIZE - 1) // PAGE_SIZE + 1
        request_count = max_num_seqs if max_num_requests is None else max_num_requests
        if request_count < 1:
            raise ValueError("max_num_requests must be positive")

        torch.cuda.empty_cache()
        # Build at the real TP size so the weight arena subtracted below is exact; the actor must still
        # be GPU-resident here because __init__ reads its parameters.
        engine = Engine(
            hf_model=hf_model, max_seq_len=max_seq_len,
            max_gen_len=max_gen_len, max_concurrent_seqs=max_num_seqs,
            num_blocks=probe_blocks,
            rollout_tp_size=rollout_tp_size, tp_ctx=tp_ctx,
            # Same rung as the real engine: its kernel scratch and derived weights are part of the peak.
            kv_quant=quant.kv_quant, weight_quant=quant.weight_quant,
        )
        # Evict the actor to reproduce rollout-time residency.
        if offload_actor is not None:
            offload_actor()
        engine.setup()
        engine._ensure_request_buffers(request_count)
        # Hold the worst-case prompt upload (int32 token + int64 index per queued token) live.
        upload_reserve_bytes = max(0, request_count * max_seq_len - chunk_len) * 12
        upload_reserve = torch.empty(upload_reserve_bytes, dtype=torch.uint8, device=device)
        # Reset after setup: the leaves it moved into the weight arena would otherwise count twice.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        engine.generate(
            [[pad_id] * chunk_len],
            SamplingParams(temperature=0.0, max_gen_len=1, eos_token_id=-1),
        )
        torch.cuda.synchronize()
        # The KV and weight arenas are cuMem-backed and invisible to max_memory_reserved, so the
        # weight arena is subtracted explicitly.
        non_kv_peak = torch.cuda.max_memory_reserved(device)
        weight_arena = engine.weight_vmm._size if engine.weight_vmm is not None else 0
        del upload_reserve
        engine.shutdown()
        # The probe sits in reference cycles; collect it before the real engine is built.
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        if reload_actor is not None:
            reload_actor()

        target = torch.cuda.get_device_properties(device).total_memory * (1.0 - margin)
        available = target - non_kv_peak - weight_arena - side_bytes
        if available < bytes_per_page * max_num_seqs:
            raise RuntimeError(
                "KV budget profiling: non-KV peak leaves no room for even one page per slot at "
                f"max_num_seqs={max_num_seqs}, max_seq_len={max_seq_len}; lower max_response_length, "
                "train_batch_size / num_generations / rollout_oversubscribe (which set max_num_seqs) or "
                "vram_auto_calibration_margin, or add GPUs."
            )
        num_blocks = int(available // bytes_per_page)
        # Cap at the full reservation (no point paging beyond worst-case) and floor at one page/slot.
        num_blocks = max(max_num_seqs, min(num_blocks, full_blocks))

        total_gib = torch.cuda.get_device_properties(device).total_memory / (1 << 30)
        pool_gib = num_blocks * bytes_per_page / (1 << 30)
        logger.info(
            "engine KV budget | %.1f GiB VRAM, fit target %.1f GiB (%.0f%% margin), non-KV peak %.1f GiB, "
            "weight arena %.1f GiB, band %.2f GiB, request reserve %d rows + %.2f GiB upload\n"
            "  max_num_seqs = %d | num_blocks = %d (%.1f GiB) -> max concurrency for %d-token reqs: %.2fx",
            total_gib, target / (1 << 30), margin * 100, non_kv_peak / (1 << 30), weight_arena / (1 << 30),
            side_bytes / (1 << 30), request_count, upload_reserve_bytes / (1 << 30),
            max_num_seqs, num_blocks, pool_gib, max_seq_len,
            num_blocks * PAGE_SIZE / max_seq_len,
        )
        return max_num_seqs, num_blocks

    def setup(self) -> None:
        """Allocate the KV pool and components, warm up FlashInfer, build the Runner, capture graphs."""
        if self.setup_complete:
            return
        # Weight arena first, then flush the leaves it freed: the cuMem KV map draws from the driver,
        # outside torch's cache.
        self._setup_weight_vmm()
        torch.cuda.empty_cache()
        self.setup_kv_pool_and_page_table()
        self._setup_scheduler()
        self._setup_prefill_wrapper()
        self._setup_decode()
        # Under TP every rank must draw identical sampling noise.
        sampling_seed = TP_SAMPLING_SEED if self.tp_ctx is not None else None
        self.sampling_generator = make_sampling_generator(self.device, seed=sampling_seed)
        self.warmup()

        from .base.slot_table import SlotTable
        from .buffers import ModelDims
        from .runner import Runner
        self.slot_table = SlotTable(self.max_num_seqs, self.device)
        dims = ModelDims(
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            kv_dtype=self.quant.kv_dtype,
            page_size=self.page_table.page_size,
            attn_sm_scale=self.head_dim ** -0.5,
            max_pages_per_req=self.page_table.max_num_pages_per_request,
        )
        self.runner = Runner(
            self.slot_table, self.page_table, self.scheduler, self.model,
            decode_attn_wrappers=self.decode_attn_wrappers,
            cuda_graphs=self.cuda_graphs,
            sampling_generator=self.sampling_generator,
            device=self.device,
            dims=dims,
            prefill_wrapper=self.prefill_attn_wrapper,
            prefill_ragged_wrapper=self.prefill_ragged_wrapper,
            packed_kv=self.packed_kv,
        )
        if self.quant.weight_quant is not None:
            self._tune_gemm_schedules()
        # Warm NCCL before capture so captured collectives use pre-allocated buffers; a TP capture
        # needs non-expandable segments (see _stable_capture_pool).
        with _stable_capture_pool() if self.tp_ctx is not None else contextlib.nullcontext():
            if self.tp_ctx is not None:
                self.tp_ctx.warmup()
            self.runner.capture_decode_graphs()
        self.setup_complete = True

    def _tune_gemm_schedules(self) -> None:
        """Tune each quantized GEMM's tile schedule per (shape, width) before capture bakes it in.
        Int4 also tunes prefill widths; that transient scratch is outside the KV budget and uses the margin."""
        derived = []
        for layer in self.model.layers:
            derived += [layer.attn.derived_qkv, layer.attn.derived_o,
                        layer.mlp.derived_gate_up, layer.mlp.derived_down]
        derived = [d for d in derived if d is not None]
        widths = tuple(self.runner.capture_sizes)
        # ``default=0``: a configuration that captures no graph still runs prefill widths.
        prefill = gemm.prefill_widths(max(DEFAULT_MAX_NUM_BATCHED_TOKENS, self.max_num_seqs),
                                      max(widths, default=0))
        seconds = (gemm.tune_machete_schedules(derived, widths + prefill)
                   + gemm.tune_w8a8_schedules(derived, widths))
        logger.info("Engine.setup: quantized GEMM schedules tuned in %.1fs", seconds)

    def shutdown(self) -> None:
        """Release owned tensors + captured graphs; borrowed HF modules stay live."""
        if self.cuda_graphs is not None:
            self.cuda_graphs.reset()
        self.cuda_graphs = None
        self.decode_attn_wrappers.clear()
        self.decode_workspace = None
        self.prefill_attn_wrapper = None
        self.prefill_ragged_wrapper = None
        self.kv_pool = None
        if self.kv_vmm is not None:
            self.kv_vmm.close()
            self.kv_vmm = None
        if self.packed_kv is not None:
            self.packed_kv.close()
            self.packed_kv = None
        if self.weight_vmm is not None:
            self.weight_vmm.close()
            self.weight_vmm = None
        self.page_table = None
        self.scheduler = None
        self.slot_table = None
        self.runner = None
        self.workspace_buffer = None
        self.prefill_ragged_workspace = None
        self.setup_complete = False

    def reload_weights(self) -> None:
        """Refresh fused QKV / gate-up snapshots from their leaves, in place so captured graphs stay valid."""
        # Reading an unmapped weight arena faults; the next resync refreshes the snapshots anyway.
        if self.weight_vmm is not None and not self.weight_vmm.mapped:
            return
        # Owned W8 destinations were already refreshed directly from each resync shard.
        for layer in (() if self.model.streamed_weight_targets else self.model.layers):
            layer.attn.refresh_fused_qkv_weight()
            layer.attn.refresh_derived()
            layer.mlp.refresh_fused_weight()
            layer.mlp.refresh_derived()

    def load_tp_weights(self, named_full: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Slice each full weight to this rank's shard and fill its served destination.
        Streamed W8 targets quantize the shard directly; other weights copy bf16 and refresh snapshots."""
        bufs = self.model.tp_weight_buffers
        targets = self.model.streamed_weight_targets
        seen = set()
        with torch.no_grad():
            for name, full in named_full:
                if name not in bufs:
                    continue
                shard = self.shard_plan.slice_for_rank(name, full, self.tp_rank)
                if name in targets:
                    derived, row = targets[name]
                    # Rowwise quantization commutes with concatenating Q/K/V or gate/up rows, so no
                    # fused staging buffer is needed.
                    shard = shard.to(device=self.device, dtype=torch.bfloat16).contiguous()
                    if tuple(shard.shape) != tuple(bufs[name].shape):
                        raise ValueError(f"Weight shape mismatch at {name}: {tuple(shard.shape)} "
                                         f"!= {tuple(bufs[name].shape)}")
                    derived.refresh(shard, row_start=row)
                    seen.add(name)
                    del shard
                    continue
                bufs[name].copy_(shard)
                seen.add(name)
        if targets:
            missing = set(bufs) - seen
            if missing:
                raise RuntimeError(f"Streamed weight resync missing {len(missing)} tensors: "
                                   f"{sorted(missing)[:8]}")
        self.reload_weights()

    def reseed(self, seed: int) -> None:
        """Reseed the engine's private sampling RNG (decoupled from ``torch.manual_seed``)."""
        if self.sampling_generator is not None:
            self.sampling_generator.manual_seed(int(seed))

    def release_kv(self) -> None:
        """Release the KV pool's physical pages, keeping the VA so captured graphs stay valid.
        Idempotent."""
        if self.packed_kv is not None:
            if not self.packed_kv.resident:
                return
            self.packed_kv.release()
        elif self.kv_pool is None:
            return
        else:
            self.kv_vmm.sleep()
            self.kv_pool = None
        torch.cuda.empty_cache()

    def acquire_kv(self) -> None:
        """Re-map the KV pool onto the same VA; stale contents are never read. Idempotent."""
        if self.packed_kv is not None:
            if not self.packed_kv.resident:
                self.packed_kv.acquire()
            return
        if self.kv_pool is not None:
            return
        if self.kv_vmm is None:
            raise RuntimeError("Engine.acquire_kv(): call setup() before acquire_kv()")
        self.kv_vmm.wake_up()
        self.kv_pool = self.kv_vmm.tensor

    def unmap_weight_pool(self) -> None:
        """Release the weight arena's physical pages, keeping the VA; a re-map must be followed by a refill."""
        if self.weight_vmm is not None:
            self.weight_vmm.unmap()

    def map_weight_pool(self) -> None:
        """Re-map the weight arena onto the same VA; contents are uninitialized until ``load_tp_weights``."""
        if self.weight_vmm is not None:
            self.weight_vmm.map_physical()

    def generate(
        self,
        token_id_lists: list[list[int] | Tensor],
        sampling_params: SamplingParams,
        gen_lens: list[int] | None = None,
        stop_condition: Callable[[list[Sequence]], bool] | None = None,
    ) -> list[Sequence]:
        """Generate until every sequence completes; ``gen_lens`` caps generation per sequence.
        ``stop_condition(completed)`` ends the run early, returning unfinished sequences as ``Status.PARTIAL``."""
        if not self.setup_complete:
            raise RuntimeError("Engine.setup() must be called before generate()")
        resident = self.packed_kv.resident if self.packed_kv is not None else self.kv_pool is not None
        if not resident:
            raise RuntimeError(
                "Engine.generate(): KV pool released; call acquire_kv() before generate()"
            )
        if sampling_params.return_logprobs and sampling_params.temperature <= 0:
            raise ValueError(
                "return_logprobs requires temperature > 0: greedy commits the in-graph "
                "next_argmax, whose step pairing with the emitted logits is not guaranteed "
                "(and a point mass has no correction-relevant density)."
            )
        # Requests beyond max_num_seqs wait in the scheduler queue and are admitted as slots free.
        sequences = self.init_request(token_id_lists, sampling_params, gen_lens)
        # run() mutates these Sequences in place; return them in input order.
        self.runner.run(sequences, sampling_params, stop_condition=stop_condition)
        return sequences

    # ---- internals ----

    def setup_kv_pool_and_page_table(self) -> None:
        """Allocate the KV pool (plain or packed) and the page table; ``num_blocks`` must cover one page per slot."""
        max_pages_per_request = (self.max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        full_reservation = self.max_num_seqs * max_pages_per_request
        # Every TP rank needs the same pool geometry; take the group minimum over the gloo group.
        if self.tp_ctx is not None and self.rollout_tp_size > 1:
            import torch.distributed as dist
            t = torch.tensor([self.num_blocks], dtype=torch.int64)
            dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.tp_ctx.tp_group)
            self.num_blocks = int(t.item())
        if self.num_blocks < self.max_num_seqs:
            raise ValueError(
                f"num_blocks ({self.num_blocks}) < max_num_seqs ({self.max_num_seqs}): the pool "
                "cannot hold one baseline page per slot."
            )
        num_blocks = self.num_blocks
        if _kv_packed(self.quant.kv_quant):
            # The page scratch only holds one mixed step's plan, which cannot exceed either bound.
            self.packed_kv = PackedKVPools(
                self.num_layers, num_blocks, min(num_blocks, full_reservation), self.max_num_seqs,
                PAGE_SIZE, self.num_kv_heads, self.head_dim, self.quant.kv_quant, self.device,
            )
            pool_bytes = num_blocks * PackedKVPools.bytes_per_page(
                self.num_layers, PAGE_SIZE, self.num_kv_heads, self.head_dim,
                self.quant.kv_quant)
            kv_quant = self.quant.kv_quant
            served = f" | band {'/'.join(band_ops.BAND_ARITHMETIC)}" if kv_quant.banded else ""
            logger.info("Engine.setup: packed KV rung %s%s", kv_rung_name(kv_quant), served)
        else:
            self.kv_pool_shape = (
                self.num_layers, num_blocks, 2, PAGE_SIZE,
                self.num_kv_heads, self.head_dim,
            )
            self.kv_vmm = KVVMMPool(self.kv_pool_shape, self.quant.kv_dtype, self.device)
            self.kv_pool = self.kv_vmm.tensor
            self.kv_pool.zero_()  # one-time; stale contents are never read afterwards
            pool_bytes = self.kv_pool.numel() * self.kv_pool.element_size()
        cache_tokens = num_blocks * PAGE_SIZE
        pool_gib = pool_bytes / (1 << 30)
        logger.info(
            "Engine.setup: GPU KV cache %.2f GiB = %d tokens (%d blocks × %d) | max_num_seqs %d | "
            "max concurrency for %d-token requests: %.2fx",
            pool_gib, cache_tokens, num_blocks, PAGE_SIZE, self.max_num_seqs,
            self.max_seq_len, cache_tokens / self.max_seq_len,
        )
        self.page_table = PageTable(
            page_size=PAGE_SIZE,
            max_num_seqs=self.max_num_seqs,
            max_num_pages_per_request=max_pages_per_request,
            num_blocks=num_blocks,
            device=self.device,
        )
        self.page_table.clear_metadata()

    def _setup_weight_vmm(self) -> None:
        """Pack the owned weights once into a releasable VA-preserving bf16 arena.
        Fused-source leaves (q/k/v, gate/up) become row views of their fused buffer rather than own slots."""
        if self.model.streamed_weight_targets:
            self._setup_streamed_weight_vmm()
            return
        fused_groups: list[tuple[object, str, tuple[int, ...], list[Tensor]]] = []
        fused_source_ids: set[int] = set()
        for layer in self.model.layers:
            attn = layer.attn
            srcs = [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight]
            fused_groups.append((attn, "_fused_qkv_weight", tuple(attn._fused_qkv_weight.shape), srcs))
            fused_source_ids.update(id(w) for w in srcs)
            srcs = [layer.mlp._hf_gate.weight, layer.mlp._hf_up.weight]
            fused_groups.append(
                (layer.mlp, "_fused_gate_up_weight", tuple(layer.mlp._fused_gate_up_weight.shape), srcs))
            fused_source_ids.update(id(w) for w in srcs)
        # Fused-source leaves alias their fused view, so only plain buffers get a slot.
        plain = [buf for buf in self.model.tp_weight_buffers.values() if id(buf) not in fused_source_ids]

        elem = torch.empty((), dtype=self.dtype).element_size()
        shapes = [tuple(buf.shape) for buf in plain] + [shape for _, _, shape, _ in fused_groups]
        offsets: list[int] = []
        off = 0
        for shape in shapes:
            off = ((off + 511) // 512) * 512                 # 512B-align each sub-view
            offsets.append(off)
            off += math.prod(shape) * elem
        self.weight_vmm = WeightVMMPool(off, self.dtype, self.device)
        oi = 0
        for buf in plain:
            buf.data = self.weight_vmm.view(tuple(buf.shape), self.dtype, offsets[oi])
            oi += 1
        for owner, attr, shape, srcs in fused_groups:
            fused_view = self.weight_vmm.view(shape, self.dtype, offsets[oi])
            oi += 1
            setattr(owner, attr, fused_view)                 # fused snapshot IS the storage
            row = 0
            for src in srcs:
                n = src.shape[0]
                src.data = fused_view[row:row + n]           # in cat order [q;k;v] / [gate;up]
                row += n
            assert row == shape[0], f"fused rows {row} != {shape[0]} for {attr}"
        # Left mapped with uninitialized contents; the first resync fills it.

    def _setup_streamed_weight_vmm(self) -> None:
        """Place served W8 codes/scales and the unquantized bf16 leaves in the releasable weight arena.
        Projection parameters are meta tensors here."""
        tensors = [w for w in self.model.tp_weight_buffers.values() if not w.is_meta]
        visited = set()
        for derived, _ in self.model.streamed_weight_targets.values():
            if id(derived) in visited:
                continue
            visited.add(id(derived))
            tensors.extend([derived.w8a8_codes, derived.w8a8_scale])
        offsets = []
        total = 0
        for tensor in tensors:
            total = (total + 511) // 512 * 512
            offsets.append(total)
            total += tensor.numel() * tensor.element_size()
        self.weight_vmm = WeightVMMPool(total, self.dtype, self.device)
        with torch.no_grad():
            for tensor, offset in zip(tensors, offsets):
                view = self.weight_vmm.view(tuple(tensor.shape), tensor.dtype, offset)
                view.copy_(tensor)
                tensor.data = view
        logger.info("W8 weight residency | %.3f GiB arena; %d streamed projections; "
                    "BF16 embedding/norm/lm_head retained, BF16 projection storage absent",
                    self.weight_vmm._size / (1 << 30), len(self.model.streamed_weight_targets))

    def _setup_scheduler(self) -> None:
        self.tail_bucket_sizes = tuple(get_tail_bucket_sizes(self.max_num_seqs))
        self.scheduler = Scheduler(
            max_num_seqs=self.max_num_seqs,
            max_num_batched_tokens=DEFAULT_MAX_NUM_BATCHED_TOKENS,
            device=self.device,
            page_table=self.page_table,
            tail_bucket_sizes=self.tail_bucket_sizes,
        )

    def _setup_prefill_wrapper(self) -> None:
        """FlashInfer paged and ragged prefill wrappers for eager / mixed steps."""
        self.workspace_buffer = torch.empty(
            WORKSPACE_BUFFER_MB * 1024 * 1024, dtype=torch.uint8, device=self.device,
        )
        self.prefill_attn_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace_buffer, kv_layout="NHD", backend="fa2",
        )
        # Packed rungs prefill the current chunk from its own bf16 K/V over ragged extents; own
        # workspace because the two planners would otherwise write the same buffer.
        self.prefill_ragged_workspace = torch.empty(
            WORKSPACE_BUFFER_MB * 1024 * 1024, dtype=torch.uint8, device=self.device,
        )
        self.prefill_ragged_wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            self.prefill_ragged_workspace, kv_layout="NHD", backend="fa2",
        )

    def _setup_decode(self) -> None:
        """Build the decode wrappers, bind each layer's KV slice (fixed VA) and enable the compiled forward."""
        self._setup_graph_wrappers()
        for i, layer in enumerate(self.model.layers):
            if self.packed_kv is not None:
                layer.attn.kv_codes_layer = self.packed_kv.codes[i]
                layer.attn.kv_meta_layer = self.packed_kv.meta[i]
                if self.packed_kv.side is not None:
                    layer.attn.kv_side_layer = self.packed_kv.side[i]
                    layer.attn.kv_side_scale_layer = self.packed_kv.side_scale[i]
            else:
                layer.attn.kv_cache_layer = self.kv_pool[i]
        # Split the FX graph at attention ops so Inductor fuses per layer, not across the residual chain.
        raise_recompile_limit()
        self.model.enable_compiled_forward(backend=AttentionSplitBackend())

    def _setup_graph_wrappers(self) -> None:
        """One decode wrapper per capture size over prefix slices of the page-table buffers.
        They share one workspace, which is safe because ``plan(size)`` runs right before each replay."""
        page_table = self.page_table
        self.decode_workspace = torch.empty(
            WORKSPACE_BUFFER_MB * 1024 * 1024, dtype=torch.uint8, device=self.device,
        )
        sizes = (*self.tail_bucket_sizes, self.max_num_seqs)
        for size in sizes:
            # On packed rungs these only key the graphs; the attention op calls the packed kernel.
            self.decode_attn_wrappers[size] = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.decode_workspace, kv_layout="NHD", use_cuda_graph=True,
                use_tensor_cores=True,
                paged_kv_indptr_buffer=page_table.paged_kv_indptr[: size + 1],
                paged_kv_indices_buffer=page_table.paged_kv_indices,
                paged_kv_last_page_len_buffer=page_table.paged_kv_last_page_len[:size],
                backend="fa2",
            )
        logger.info(
            "Engine.setup: %d BatchDecode wrapper(s) (shared workspace)", len(sizes),
        )
        self.cuda_graphs = CUDAGraphRuntime(tp_ctx=self.tp_ctx)

    def warmup(self) -> None:
        """Absorb FlashInfer JIT cost with a 1-token plan+run."""
        dummy_qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        dummy_kv_indptr = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        dummy_kv_indices = torch.tensor([0], dtype=torch.int32, device=self.device)
        dummy_last_page_len = torch.tensor([1], dtype=torch.int32, device=self.device)
        self.prefill_attn_wrapper.plan(
            qo_indptr=dummy_qo_indptr,
            paged_kv_indptr=dummy_kv_indptr,
            paged_kv_indices=dummy_kv_indices,
            paged_kv_last_page_len=dummy_last_page_len,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_qk=self.head_dim,
            page_size=PAGE_SIZE,
            causal=True,
            q_data_type=self.dtype,
            kv_data_type=self.quant.kv_dtype,
        )
        dummy_q = torch.zeros(1, self.num_qo_heads, self.head_dim, dtype=self.dtype, device=self.device)
        pool = self.packed_kv.scratch if self.packed_kv is not None else self.kv_pool[0]
        _ = self.prefill_attn_wrapper.run(dummy_q, pool)

    def _ensure_request_buffers(self, n_req: int) -> None:
        """Persistent per-request rows, including pending requests outside the slot table."""
        row = self.max_seq_len + 1
        if (self._seq_content_pool is None or self._seq_content_pool.shape[0] < n_req
                or self._seq_content_pool.shape[1] != row):
            self._seq_content_pool = torch.empty(n_req, row, dtype=torch.int32, device=self.device)
            self._seq_logprob_pool = torch.empty(n_req, row, dtype=torch.float32, device=self.device)

    def init_request(
        self, token_id_lists: list[list[int] | Tensor], sampling_params: SamplingParams,
        gen_lens: list[int] | None = None,
    ) -> list[Sequence]:
        """Reset the page table and build Sequences backed by rows of engine-owned pools.
        The rows are reused by the next call, so GPU views must not outlive the wave."""
        self.page_table.clear_metadata()
        cap = min(self.max_gen_len, sampling_params.max_gen_len)
        row = self.max_seq_len + 1                           # covers every write (halt at max_seq_len)
        n_req = len(token_id_lists)
        lens = np.array([len(ids) for ids in token_id_lists], dtype=np.int64)
        total = int(lens.sum()) if n_req else 0
        if n_req and int(lens.max()) > self.max_seq_len:
            raise ValueError(
                f"prompt of {int(lens.max())} tokens exceeds max_seq_len={self.max_seq_len}"
            )
        self._ensure_request_buffers(n_req)
        if self._prompt_stage_pin is None or self._prompt_stage_pin.numel() < total:
            self._prompt_stage_pin = torch.empty(max(total, 1), dtype=torch.int32, pin_memory=True)
            self._prompt_idx_pin = torch.empty(max(total, 1), dtype=torch.int64, pin_memory=True)
        content_pool, logprob_pool = self._seq_content_pool, self._seq_logprob_pool
        content_pool[:n_req].fill_(-1)
        logprob_pool[:n_req].fill_(float("nan"))
        # Stage every prompt and its flat scatter target pinned, then one index_copy_ writes all
        # prefixes into their rows.
        stage = self._prompt_stage_pin.numpy()
        offset = 0
        for ids in token_id_lists:
            arr = ids.numpy() if torch.is_tensor(ids) else ids   # CPU int64 tensor: zero-copy view
            stage[offset : offset + len(arr)] = arr
            offset += len(arr)
        starts = np.zeros(n_req, dtype=np.int64)
        np.cumsum(lens[:-1], out=starts[1:])
        idx = self._prompt_idx_pin.numpy()
        idx[:total] = (np.repeat(np.arange(n_req, dtype=np.int64) * row, lens)
                       + np.arange(total, dtype=np.int64) - np.repeat(starts, lens))
        flat_gpu = torch.empty(total, dtype=torch.int32, device=self.device)
        flat_gpu.copy_(self._prompt_stage_pin[:total], non_blocking=True)
        idx_gpu = torch.empty(total, dtype=torch.int64, device=self.device)
        idx_gpu.copy_(self._prompt_idx_pin[:total], non_blocking=True)
        content_pool.view(-1).index_copy_(0, idx_gpu, flat_gpu)
        sequences: list[Sequence] = []
        offset = 0
        for i, ids in enumerate(token_id_lists):
            L = len(ids)
            gen = min(cap, gen_lens[i]) if gen_lens is not None else cap
            need = min(L + gen + 1, row)
            sequences.append(Sequence(
                seq_id=i,
                max_seq_len=self.max_seq_len,
                max_gen_len=gen,
                prompt_ids=flat_gpu[offset : offset + L],
                prompt_len=L,
                content_buf=content_pool[i, :need],
                logprob_buf=logprob_pool[i, :need],
            ))
            offset += L
        return sequences
