"""Isolated BF16 evaluation; never change the training sampler's precision or RNG."""
from contextlib import contextmanager
import gc

import torch

from kv4rl.engine import Engine
from kv4rl.logging import get_logger
from ..distributed import all_reduce_min_int
from ..distributed.fsdp import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from .resync import resync_engine_weights

logger = get_logger(__name__)


@contextmanager
def bf16_eval_engine(trainer):
    """Lend the rollout's VRAM to a fresh BF16 engine; the rollout engine, its sampler RNG and carry pool
    stay untouched. Rebuilt and profiled per call so eval graphs never persist into the training budget."""
    phase, cfg, rollout = trainer.phase, trainer.cfg, trainer.engine
    engine = None
    # Probe/model setup can consume the global RNG; evaluation must not advance it.
    with torch.random.fork_rng(devices=[trainer.device]):
        try:
            trainer.hf_model.disable_input_require_grads()
            phase.offload_optimizer_for_rollout()
            rollout.release_kv()
            rollout.unmap_weight_pool()
            load_fsdp_model_to_gpu(phase.actor_module)
            torch.cuda.empty_cache()
            length = cfg.eval_max_response_length or cfg.max_response_length
            prompt_length = cfg.eval_max_prompt_length or cfg.max_prompt_length
            slots, blocks = Engine.profile_kv_budget(
                trainer.hf_model, trainer.tokenizer,
                max_seq_len=prompt_length + length, max_gen_len=length,
                max_num_seqs=rollout.max_num_seqs, margin=cfg.vram_auto_calibration_margin,
                rollout_tp_size=cfg.rollout_tp_size, tp_ctx=rollout.tp_ctx,
                offload_actor=lambda: offload_fsdp_model_to_cpu(phase.actor_module),
                reload_actor=lambda: load_fsdp_model_to_gpu(phase.actor_module),
            )
            blocks = all_reduce_min_int(blocks, trainer.world_size, trainer.device)
            engine = Engine(
                hf_model=trainer.hf_model,
                max_seq_len=prompt_length + length, max_gen_len=length,
                max_concurrent_seqs=slots, num_blocks=blocks,
                rollout_tp_size=cfg.rollout_tp_size, tp_ctx=rollout.tp_ctx,
            )
            offload_fsdp_model_to_cpu(phase.actor_module)
            engine.setup()
            # The full KV pool must be asleep during the FSDP all-gather/resync.
            engine.release_kv()
            load_fsdp_model_to_gpu(phase.actor_module)
            resync_engine_weights(phase.actor_module, engine)
            offload_fsdp_model_to_cpu(phase.actor_module)
            torch.cuda.empty_cache()
            engine.acquire_kv()
            engine.reseed(cfg.seed + trainer.dp_rank)
            logger.info('in-loop eval: BF16 weights/activations/KV, actor weights, slots=%d blocks=%d', slots, blocks)
            yield engine
        finally:
            if engine is not None:
                engine.shutdown()
                del engine
            gc.collect()
            torch.cuda.empty_cache()
            phase.to_engine()
