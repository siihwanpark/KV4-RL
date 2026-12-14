"""Construct every :class:`GRPOTrainer` collaborator and inject them."""

from __future__ import annotations

import copy
import importlib.util
import os
from dataclasses import asdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv4rl.engine import Engine, SamplingParams, resolve_stop_token_ids
from kv4rl.engine.quant_plan import RolloutQuantPlan
from kv4rl.engine.tensor_parallel.comm import TPCommContext

from .config import GRPOConfig
from .core import MathVerify
from .distributed import (
    all_reduce_min_int, build_actor_mesh, build_fsdp_mesh, init_distributed, wrap_actor,
)
from .distributed.fsdp import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from .core.micro_batch import normalize_batch
from .phase.switch import PhaseSwitch
from .policy import ActorForward, build_reference_policy
from kv4rl.quant.rollout import parse_kv_quant, parse_weight_quant

from .rollout import Collector, RolloutAdapter
from .trainer import GRPOTrainer
from .utils.metric import MetricReporter


def build_trainer(cfg: GRPOConfig) -> GRPOTrainer:
    """Order is load-bearing: the engine's KV-budget probe runs after actor/ref/optimizer, with the
    optimizer already offloaded, so it profiles the real rollout-phase baseline."""
    hf_model, tokenizer, prompts_iter = _build_model_and_prompts(cfg)
    reward_fn = MathVerify()

    world_size, rank, _ = init_distributed()
    torch.manual_seed(cfg.seed + rank)
    device = next(hf_model.parameters()).device
    # Before the actor and engine setup, so a rejected wandb login fails the launch in seconds.
    tracker = _setup_tracker(cfg, rank)

    # TP shards the model, not the data: tp-peers in a DP group see identical data, so rollout
    # batch distribution keys on dp_size/dp_rank, not world.
    dp_size = world_size // cfg.rollout_tp_size

    # Raises on a non-integer split. Training keys on world: the actor reshards the rollout into
    # balanced 1/world slices.
    batch_plan = normalize_batch(cfg, dp_size, train_dp_size=world_size)

    actor_module, actor, ref, actor_mesh, dp_rank, dp_group = _setup_actor_and_ref(
        cfg, hf_model, world_size
    )
    optimizer = _setup_optimizer(cfg, hf_model)
    # Built before the engine because the probe's optimizer offload goes through it; the engine is
    # bound onto it inside _setup_engine.
    phase = PhaseSwitch(
        optimizer=optimizer, engine=None, actor_module=actor_module,
        hf_model=hf_model, device=device,
    )
    engine, rollout_adapter = _setup_engine(
        cfg, hf_model, tokenizer, batch_plan, phase, actor_mesh, world_size, dp_rank, device,
    )
    sampling_params = _setup_sampling_params(cfg, hf_model, tokenizer)
    # The spread-G quota stop AND-reduces per-group share bitmaps on CPU over a world gloo group
    # (tp-peers hold identical shares, so including them is harmless).
    spread_group = None
    if cfg.partial_rollout and batch_plan.spread_g and world_size > 1:
        import torch.distributed as dist
        spread_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    collector = Collector(
        adapter=rollout_adapter, reward_fn=reward_fn,
        prompts_iter=prompts_iter, batch_plan=batch_plan, cfg=cfg,
        sampling_params=sampling_params, device=device, spread_group=spread_group,
    )
    metric = MetricReporter(
        cfg=cfg, device=device, optimizer=optimizer, batch_plan=batch_plan,
        world_size=world_size,
    )

    trainer = GRPOTrainer(
        cfg,
        hf_model=hf_model,
        tokenizer=tokenizer,
        prompts_iter=prompts_iter,
        device=device,
        world_size=world_size,
        rank=rank,
        dp_size=dp_size,
        dp_rank=dp_rank,
        dp_group=dp_group,
        batch_plan=batch_plan,
        actor=actor,
        actor_module=actor_module,
        ref=ref,
        optimizer=optimizer,
        phase=phase,
        engine=engine,
        collector=collector,
        metric=metric,
        tracker=tracker,
    )
    # Bound after construction: its state getter/setter are the trainer's own methods.
    trainer.checkpoint_manager = _setup_checkpoint_manager(
        cfg, optimizer, actor_module, tokenizer, actor_mesh,
        trainer._snapshot_trainer_state, trainer._restore_trainer_state,
    )
    return trainer


def _build_model_and_prompts(cfg: GRPOConfig):
    """Model, tokenizer and this DP rank's prompt iterator; unregistered datasets raise."""
    from .rollout import build_prompts_iter

    device = torch.device("cuda")
    torch.manual_seed(cfg.seed)
    # Idempotent — the second call inside build_trainer is a no-op once initialized.
    world_size, rank, _ = init_distributed()

    tokenizer, hf_model = _load_model_and_tokenizer(cfg.model_name)
    hf_model = hf_model.to(device)

    hf_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # The input-require-grads hook starts off; PhaseSwitch enables it only for the update.

    # tp-peers within a DP group must draw identical prompts so their replicated TP rollout stays
    # in lockstep.
    dp_size = world_size // cfg.rollout_tp_size
    dp_rank = rank // cfg.rollout_tp_size   # mesh (dp,tp) is row-major: tp = inner dim
    prompts_iter = build_prompts_iter(cfg, dp_rank, dp_size)
    return hf_model, tokenizer, prompts_iter


def _load_model_and_tokenizer(model_name: str):
    # FA3 ships Hopper (sm_90a) kernels only, and transformers enables it on any GPU once installed.
    hopper = torch.cuda.get_device_capability()[0] == 9
    if hopper and importlib.util.find_spec("flash_attn_3") is not None:
        attn = "flash_attention_3"
    elif importlib.util.find_spec("flash_attn") is not None:
        attn = "flash_attention_2"
    else:
        raise RuntimeError("the packed actor forward needs flash_attn, or flash_attn_3 on Hopper "
                           "(varlen attention)")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation=attn,
    )
    return tokenizer, model


def _setup_tracker(cfg: GRPOConfig, rank: int):
    """The wandb run on rank 0 when ``report_to`` asks for one, else None.

    A fresh launch starts a new run and records its id in ``output_dir``; a resumed launch reads that id
    back and continues the same run. A fixed id per ``output_dir`` would instead be refused for good
    once its run had been deleted on the server."""
    if cfg.report_to != "wandb" or rank != 0:
        return None
    import wandb
    os.makedirs(cfg.output_dir, exist_ok=True)
    id_path = os.path.join(cfg.output_dir, "wandb_run_id")
    if cfg.resume_from and os.path.exists(id_path):
        with open(id_path) as f:
            return wandb.init(config=asdict(cfg), dir=cfg.output_dir, id=f.read().strip(),
                              resume="allow")
    run = wandb.init(config=asdict(cfg), dir=cfg.output_dir)
    with open(id_path, "w") as f:
        f.write(run.id + "\n")
    return run


def _setup_actor_and_ref(cfg: GRPOConfig, hf_model, world_size: int):
    # The FSDP2 wrapper serves only the gradient path; the engine owns its weights, resynced at
    # each rollout boundary.
    actor_mesh = build_actor_mesh(world_size, tp_size=cfg.rollout_tp_size)
    # FSDP shards over a 1D full-world mesh, independent of the rollout mesh's dp sub-dim.
    fsdp_mesh = build_fsdp_mesh(world_size)
    # tp-peers hold replicated data, so DP-scoped collectives use the mesh's dp group (world at tp=1).
    dp_rank = actor_mesh["dp"].get_local_rank()
    dp_group = actor_mesh.get_group("dp") if cfg.rollout_tp_size > 1 else None
    kl_active = cfg.kl_coef > 0
    # fully_shard turns hf_model's weights into DTensors in place, which forbid deepcopy, so
    # snapshot the frozen ref before wrapping the actor.
    snapshot = copy.deepcopy(hf_model) if kl_active else None
    # Upcast before sharding so the sharded param is the fp32 Adam master (compute stays bf16 via
    # MixedPrecisionPolicy); in a bf16 master small RL updates fall below the ULP and round away.
    hf_model.float()
    actor_module = wrap_actor(hf_model, fsdp_mesh)
    actor = ActorForward(actor_module, temperature=cfg.temperature)
    ref = (
        build_reference_policy(snapshot, temperature=cfg.temperature, fsdp_mesh=fsdp_mesh)
        if kl_active else None
    )
    return actor_module, actor, ref, actor_mesh, dp_rank, dp_group


def _setup_optimizer(cfg: GRPOConfig, hf_model):
    # The fp32 sharded params are the master weights, so plain AdamW over the DTensor shards suffices.
    trainable = [p for p in hf_model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        trainable, lr=cfg.learning_rate, betas=cfg.betas, weight_decay=cfg.weight_decay,
    )


def _setup_engine(
    cfg: GRPOConfig, hf_model, tokenizer, batch_plan, phase, actor_mesh,
    world_size: int, dp_rank: int, device,
):
    # max_num_seqs caps admission; num_blocks is the profiled VRAM page budget the scheduler
    # admits and recompute-preempts within.
    phase.offload_optimizer_for_rollout()
    torch.cuda.empty_cache()
    max_seq_len = cfg.max_prompt_length + cfg.max_response_length
    # The slot cap covers the whole partial pool, which holds more than one training quota.
    max_num_seqs = batch_plan.rollout_slot_cap(cfg)
    # Built once: it registers process-singleton pynccl/custom-AR handles, and the probe must size
    # its weight arena at the real tp.
    tp_ctx = _build_tp_ctx(cfg, actor_mesh)
    # Parsed once so the probe and the engine it sizes stand up the same quantization rungs.
    quant = RolloutQuantPlan(
        kv_quant=parse_kv_quant(cfg.engine_kv_quant),
        weight_quant=parse_weight_quant(cfg.engine_weight_quant,
                                        cfg.engine_weight_quant_scales or None),
    )
    max_num_seqs, num_blocks = Engine.profile_kv_budget(
        hf_model, tokenizer,
        max_seq_len=max_seq_len,
        max_gen_len=cfg.max_response_length,
        max_num_seqs=max_num_seqs, margin=cfg.vram_auto_calibration_margin,
        max_num_requests=(batch_plan.rollout_pool_groups(cfg)
                          * batch_plan.rollout_num_generations),
        quant=quant,
        rollout_tp_size=cfg.rollout_tp_size, tp_ctx=tp_ctx,
        # Evict the FSDP actor so the probe measures rollout-phase residency.
        offload_actor=lambda: offload_fsdp_model_to_cpu(hf_model),
        reload_actor=lambda: load_fsdp_model_to_gpu(hf_model),
    )
    # Ranks must agree on the page budget (rollout is rank-local but the pool is uniform).
    num_blocks = all_reduce_min_int(num_blocks, world_size, device)
    engine = Engine(
        hf_model=hf_model,
        max_seq_len=max_seq_len,
        max_gen_len=cfg.max_response_length,
        max_concurrent_seqs=max_num_seqs,
        num_blocks=num_blocks,
        rollout_tp_size=cfg.rollout_tp_size,
        tp_ctx=tp_ctx,
        kv_quant=quant.kv_quant,
        weight_quant=quant.weight_quant,
    )
    phase.engine = engine
    engine.setup()
    # Seed by DP rank, not world rank: tp-peers must draw identical sampling noise or their
    # replicated TP forwards diverge.
    engine.reseed(cfg.seed + dp_rank)

    rollout_adapter = RolloutAdapter(engine=engine, tokenizer=tokenizer)
    return engine, rollout_adapter


def _build_tp_ctx(cfg: GRPOConfig, actor_mesh) -> TPCommContext | None:
    """Per-rank TP comm context, or None at tp=1. PyNccl drives NCCL itself, so it attaches to a
    gloo subgroup built from this rank's row of the [dp, tp] actor mesh."""
    if cfg.rollout_tp_size <= 1:
        return None
    import torch.distributed as dist
    ranks_per_group = [row.tolist() for row in actor_mesh.mesh]
    tp_group, _ = dist.new_subgroups_by_enumeration(ranks_per_group, backend="gloo")
    return TPCommContext(
        tp_group=tp_group,
        tp_rank=actor_mesh["tp"].get_local_rank(),
        tp_size=cfg.rollout_tp_size,
    )


def _setup_sampling_params(cfg: GRPOConfig, hf_model, tokenizer) -> SamplingParams:
    # generation_config terminators; without them chat models run to max_R.
    stop_ids = resolve_stop_token_ids(hf_model, tokenizer)
    # GRPOConfig rejects a correction paired with a truncated law, so recording here is always exact.
    return SamplingParams(
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        max_gen_len=cfg.max_response_length,
        eos_token_id=tokenizer.eos_token_id,
        stop_token_ids=stop_ids or None,
        return_logprobs=cfg.rollout_correction != "none" or cfg.log_behavior_logprobs,
    )


def _setup_checkpoint_manager(
    cfg: GRPOConfig, optimizer, actor_module, tokenizer, actor_mesh,
    trainer_state_getter, trainer_state_setter,
):
    from .checkpoint import CheckpointManager
    return CheckpointManager(
        # The sharded module, so the DTensor gather/broadcast helpers see it.
        model=actor_module,
        optimizer=optimizer,
        tokenizer=tokenizer,
        base_dir=cfg.output_dir,
        save_steps=cfg.save_steps,
        max_ckpt_to_keep=cfg.max_ckpt_to_keep,
        trainer_state_getter=trainer_state_getter,
        trainer_state_setter=trainer_state_setter,
        fsdp_mesh=actor_mesh,
    )
