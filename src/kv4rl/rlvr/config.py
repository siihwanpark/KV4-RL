"""GRPO trainer configuration — single source of truth for every RL flag."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class GRPOConfig:
    # --- Model ---
    model_name: str = "Qwen/Qwen3-4B-Base"

    # --- Data ---
    max_prompt_length: int = 1024
    max_response_length: int = 16384

    # --- Sampling (rollout) ---
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1

    # --- GRPO loop ---
    # Batch knobs are GLOBAL across DP ranks, in prompts; the global batch is split
    # over world_size. grad-accum is derived, not configured.
    num_iterations: int = 600
    train_batch_size: int = 128                # global prompts per iter
    num_generations: int = 8                   # G
    # prompts per optimizer step; T // M = steps per iter. M == T => on-policy.
    ppo_mini_batch_size: int = 128
    ppo_epochs: int = 1                        # passes over each rollout

    # --- Train ---
    # VRAM fraction kept free for fragmentation / non-profiled transients. Shared by both
    # startup calibrations: the token-budget probe and the concurrency-cap profile.
    vram_auto_calibration_margin: float = 0.15
    learning_rate: float = 1e-6
    lr_warmup_ratio: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # --- Loss ---
    # DAPO's clip-higher and its recipe's dual-clip over a group-norm advantage (README, "Default GRPO
    # configuration"). At one optimizer step per iteration the ratio stays 1 and neither bound binds.
    eps_low: float = 0.2
    eps_high: float = 0.28
    dual_clip_c: float = 10.0
    group_eps: float = 1e-6

    # --- KL ---
    # 0 drops the KL term, and with it the reference model.
    kl_coef: float = 0.0

    # --- Partial rollout (async, colocate-preserving) ---
    # Rollout stops once the group quota completes; unfinished sequences resume next iter under new
    # weights. Hard staleness bound: a group first drawn at iter b trains by iter b+max_staleness.
    partial_rollout: bool = True
    # β: fresh draws keep the in-flight pool at quota*(1+β). Single-wave collect requires
    # β <= 1.0 (leftover pool = β*T is what keeps protected <= quota).
    rollout_oversubscribe: float = 1.0
    max_staleness: int = 12                    # η: max policy-version age of any trained token

    # Off-policy correction: "none" = decoupled-anchor only (logp_old recompute);
    # "tis" = truncated behavior-IS weight on top, on the KL-in-loss term as on the policy gradient.
    rollout_correction: Literal["none", "tis"] = "tis"
    tis_clip: float = 5.0                      # C in sg[min(pi_prox/pi_behav, C)]
    # Record the engine's behavior logprob and report the off-policy dose (probs_diff, logw
    # statistics) without correcting for it: the tis path's diagnostics with the weight held at 1.
    log_behavior_logprobs: bool = True

    # --- Quantized rollout (spec strings parsed by kv4rl.quant.rollout) ---
    engine_kv_quant: str = "none"
    engine_act_quant: str = "none"
    engine_weight_quant: str = "none"
    # int4-g128-awq only: scales file from `python -m kv4rl.quant.awq`, one vector per fused group
    # (q/k/v and gate/up searched together).
    engine_weight_quant_scales: str = ""

    # --- Distributed ---
    # Rollout engine TP degree; the actor's FSDP wrapper always shards over the full world.
    rollout_tp_size: int = 2

    # --- Checkpoint ---
    output_dir: str = "outputs/grpo"
    # Save a resume bundle every N outer iterations. 0 disables.
    save_steps: int = 50
    # Resume-bundle retention. 0 disables rotation; final/ is never rotated.
    max_ckpt_to_keep: int = 0
    # After the last iteration, write an export bundle to output_dir/final/.
    save_final: bool = True
    # Path to a checkpoint-<step> dir.
    resume_from: str | None = None

    # --- Logging ---
    # "wandb" logs every iteration's metrics and each evaluation from rank 0; the standard WANDB_*
    # environment variables (API key, project, entity, run name, group, tags) configure the run.
    report_to: Literal["none", "wandb"] = "none"

    # --- Eval ---
    # 0 disables.
    eval_steps: int = 100
    eval_force_bf16: bool = True  # True evaluates in an isolated BF16 engine; False uses the live sampler.
    # list[str] (not tuple) so HfArgumentParser parses ``--eval_tasks math`` as
    # nargs="+" rather than char-splitting the token.
    eval_tasks: list[str] = field(default_factory=lambda: ["math", "aime24", "aime25"])
    # Extra tasks at the final update, unioned with eval_tasks.
    eval_final_tasks: list[str] = field(default_factory=list)
    eval_max_examples: int = 0                 # 0 = full benchmark; positive = debug/subset cap
    eval_max_prompt_length: int | None = None  # BF16 engine prompt headroom; None -> max_prompt_length
    eval_max_response_length: int | None = None  # None -> cfg.max_response_length
    # MATH and AIME sample at the shared eval_aime_temperature/top_p; k samples give avg@k and pass@k.
    eval_math_k: int = 8
    eval_aime_k: int = 32
    eval_amc_k: int = 32
    eval_olympiad_k: int = 8
    eval_minerva_k: int = 8
    eval_aime_temperature: float = 0.6
    eval_aime_top_p: float = 0.95

    # --- Seed ---
    seed: int = 42

    def __post_init__(self):
        # Head-count divisibility by rollout_tp_size is checked in build_qwen3_plan, world % tp in
        # build_actor_mesh.
        if self.rollout_tp_size < 1:
            raise ValueError(f"rollout_tp_size must be >= 1 (got {self.rollout_tp_size})")
        if self.partial_rollout:
            if self.max_staleness < 1:
                raise ValueError(
                    f"partial_rollout requires max_staleness >= 1 (got {self.max_staleness}); "
                    "eta=0 IS the synchronous path — turn partial_rollout off instead."
                )
            if not 0.0 <= self.rollout_oversubscribe <= 1.0:
                raise ValueError(
                    f"rollout_oversubscribe must be in [0, 1] (got {self.rollout_oversubscribe}): "
                    "beta <= 1 is what keeps protected <= quota and the staleness bound "
                    "leak-free."
                )
        if self.rollout_correction == "tis" and self.tis_clip < 1.0:
            raise ValueError(
                f"tis_clip must be >= 1.0 (got {self.tis_clip}): the factor "
                "sg[min(pi_prox/pi_behav, C)] needs C >= 1 — C <= 0 flips the pg sign, "
                "0 < C < 1 shrinks even exactly-on-policy tokens. All silently."
            )
        if (self.rollout_correction != "none" or self.log_behavior_logprobs) and (
                self.top_k > 0 or self.top_p < 1.0):
            raise ValueError(
                f"rollout_correction={self.rollout_correction!r} / "
                f"log_behavior_logprobs={self.log_behavior_logprobs} read pi_prox/pi_behav, so "
                f"the recorded pi_behav must BE the sampling law, but top_k={self.top_k} / "
                f"top_p={self.top_p} truncates it. The engine records the raw temperature-softmax "
                "density (pre-truncation), so the importance weight would carry the truncated mass "
                "as bias. Use pure temperature sampling (top_k<=0, top_p=1.0), or run with "
                "rollout_correction='none' and log_behavior_logprobs=False.")
        self._validate_rollout_quant()
        for name in ("eval_math_k", "eval_aime_k", "eval_amc_k", "eval_olympiad_k", "eval_minerva_k"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.eval_max_examples < 0:
            raise ValueError("eval_max_examples must be >= 0 (0 means the full benchmark)")
        if self.eval_max_prompt_length is not None and self.eval_max_prompt_length < 1:
            raise ValueError("eval_max_prompt_length must be >= 1")

    def _validate_rollout_quant(self) -> None:
        # Local import: this module is deliberately torch-free, and the parsers live with the
        # quantization contract so a spec string has exactly one reader.
        from kv4rl.quant.rollout import (
            check_rung_pairing, parse_act_quant, parse_kv_quant, parse_weight_quant,
        )

        parse_kv_quant(self.engine_kv_quant)          # raises on a malformed spec string
        act = parse_act_quant(self.engine_act_quant)
        if self.engine_weight_quant == "int4-g128-awq":
            if not os.path.isfile(self.engine_weight_quant_scales):
                raise ValueError(f"engine_weight_quant='int4-g128-awq' needs engine_weight_quant_scales to "
                                 f"name an existing file (got {self.engine_weight_quant_scales!r})")
        elif self.engine_weight_quant_scales:
            raise ValueError("engine_weight_quant_scales only goes with engine_weight_quant='int4-g128-awq'")
        weight = parse_weight_quant(self.engine_weight_quant, self.engine_weight_quant_scales or None)
        check_rung_pairing(act, weight)
        if weight is not None and self.rollout_tp_size <= 1:
            raise ValueError("engine_weight_quant is supported only with rollout_tp_size > 1")
