"""GRPO outer-loop trainer; collaborators are built and injected by :func:`kv4rl.rlvr.builder.build_trainer`."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from kv4rl.logging import get_logger

from .config import GRPOConfig
from .core import compute_grpo_outcome_advantage, compute_policy_loss, kl_loss_term
from .utils.divergence import DivergenceMonitor
from .utils.metric import MetricFiles
from .distributed import (
    all_reduce_max_int,
    all_reduce_min_int,
)
from .rollout.reshard import balanced_partition, deinterleave_spread_g, gather_global_rollout
from .distributed.fsdp import reset_fsdp2_after_oom
from .rollout import RolloutBatch
from .core.micro_batch import BatchPlan, iter_micro_batches, num_token_micro_batches

if TYPE_CHECKING:
    from .eval import EvalResult

logger = get_logger(__name__)


def rollout_iteration_seed(base_seed: int, dp_rank: int, iter_idx: int) -> int:
    """Collision-free per-(DP rank, iteration) seed, independent of the run's planned length, so a
    resumed or extended run samples as an uninterrupted one would."""
    if dp_rank < 0 or iter_idx < 0 or iter_idx >= 1 << 32:
        raise ValueError(f"invalid rollout seed coordinates: dp_rank={dp_rank}, iter={iter_idx}")
    return (int(base_seed) + (int(dp_rank) << 32) + int(iter_idx)) % (1 << 63)


class GRPOTrainer:
    """Outer-loop GRPO trainer; ``fit()`` runs ``cfg.num_iterations`` of ``_step``."""

    # No-grad logp passes build no autograd graph, so they take a larger token budget than the grad
    # micro and are never the binding memory constraint.
    _LOGP_BUDGET_RATIO = 1.5

    def __init__(
        self,
        cfg: GRPOConfig,
        *,
        hf_model,
        tokenizer,
        prompts_iter: Iterator[tuple[str, str]],
        device,
        world_size: int,
        rank: int,
        dp_size: int,
        dp_rank: int,
        dp_group,
        batch_plan: BatchPlan,
        actor,
        actor_module,
        ref,
        optimizer,
        phase,
        engine,
        collector,
        metric,
        tracker=None,
    ):
        self.cfg = cfg
        self.hf_model = hf_model
        self.tokenizer = tokenizer
        self.prompts_iter = prompts_iter
        self.device = device
        self.world_size = world_size
        self.rank = rank
        self.dp_size = dp_size
        self.tp_size = world_size // dp_size   # rollout TP degree; world = dp_size * tp_size
        self.dp_rank = dp_rank
        self._dp_group = dp_group
        self._batch = batch_plan
        # Both budgets are set by _calibrate_token_budget before the first update.
        self._logp_max_token_len = 0
        self._grad_max_token_len = 0
        self.actor = actor
        self.actor_module = actor_module
        self.ref = ref
        self.optimizer = optimizer
        self.phase = phase
        self.engine = engine
        self.collector = collector
        self.metric = metric
        # The wandb run on rank 0 when report_to asks for one, else None.
        self.tracker = tracker
        # Rank 0's metric files in output_dir, written whether or not a tracker is on.
        self.metric_files = MetricFiles(cfg.output_dir) if rank == 0 else None
        # Bound by the builder after construction.
        self.checkpoint_manager = None

        self._global_iter: int = 0
        # LR schedule over optimizer steps, applied manually to every param group.
        self._lr_step: int = 0
        self._total_opt_steps: int = cfg.num_iterations * self._batch.steps_per_iter
        self._lr_warmup_steps: int = round(cfg.lr_warmup_ratio * self._total_opt_steps)
        # Thresholds are DivergenceMonitor defaults, not user knobs.
        self._divergence_monitor = DivergenceMonitor()
        self._diverged_reason: str | None = None
        self._log_batch_plan(cfg)

    def _log_batch_plan(self, cfg: GRPOConfig) -> None:
        if self.rank != 0:
            return
        b = self._batch
        logger.info(
            "batch plan | dp_size=%d (world=%d, rollout_tp=%d)  policy=%s\n"
            "  global : train_batch_size=%d prompts  ppo_mini_batch_size=%d prompts  "
            "num_generations=%d  effective_batch=%d samples\n"
            "  per-DP-group: prompts/iter=%d (×%d gen)  rollout quota=%d samples\n"
            "  per-rank train: minibatch=%d prompts (%d samples)  "
            "micro=token-budget (auto-calibrated)\n"
            "  schedule: minibatches/iter=%d  ppo_epochs=%d  optimizer_steps/iter=%d  total_steps=%d",
            b.dp_size, self.world_size, cfg.rollout_tp_size,
            "ON-POLICY" if b.on_policy else "OFF-POLICY (rollout reuse)",
            cfg.train_batch_size, cfg.ppo_mini_batch_size, cfg.num_generations,
            cfg.train_batch_size * cfg.num_generations,
            b.rollout_draw_prompts, b.rollout_num_generations, b.rollout_samples_per_rank,
            b.train_mini_prompts_per_rank, b.train_mini_samples,
            b.n_minibatches, b.ppo_epochs, b.steps_per_iter, self._total_opt_steps,
        )

    def _snapshot_trainer_state(self) -> dict:
        return {"global_iter": int(self._global_iter), "lr_step": int(self._lr_step),
                "prompt_stream": self.prompts_iter.state_dict()}

    def _restore_trainer_state(self, payload: dict) -> None:
        self._global_iter = int(payload.get("global_iter", 0))
        self._lr_step = int(payload.get("lr_step", self._global_iter))
        self.prompts_iter.load_state_dict(payload["prompt_stream"])
        logger.info("[ckpt] resumed at global_iter=%d", self._global_iter)

    def _save_carry_pool(self, ckpt_dir: str | Path) -> None:
        """Per-rank carry-pool sidecar in the resume bundle, written via tmp+rename."""
        pool = self.collector.carry
        if pool is None:
            return
        path = Path(ckpt_dir) / f"carry_rank{self.rank}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {"world_size": self.world_size,
             "rollout_correction": self.cfg.rollout_correction,
             "pool": pool.state_dict()},
            tmp,
        )
        tmp.replace(path)

    def _restore_carry_pool(self, ckpt_dir: str | Path) -> bool:
        """True only if this rank restored its pool; any failure leaves it empty. The caller votes across
        ranks because under spread-G the pool is a global invariant (all-or-none)."""
        pool = self.collector.carry
        if pool is None:
            return True                        # partial rollout off — nothing to align
        path = Path(ckpt_dir) / f"carry_rank{self.rank}.pt"
        if not path.exists():
            logger.warning("[ckpt] no %s — carry pool starts empty (warmup)", path.name)
            return False
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:   # unreadable sidecar == missing
            logger.warning("[ckpt] carry sidecar %s unreadable (%s) — starting empty",
                           path.name, e)
            return False
        saved_records = payload.get("rollout_correction", "none") != "none"
        need_records = self.cfg.rollout_correction != "none" or self.cfg.log_behavior_logprobs
        if need_records and not saved_records:
            logger.warning(
                "[ckpt] carry sidecar recorded without behavior logprobs but "
                "rollout_correction=%s needs them — dropping carried groups (warmup)",
                self.cfg.rollout_correction,
            )
            return False
        if payload.get("world_size") != self.world_size or payload["pool"].get("G") != pool.G:
            logger.warning(
                "[ckpt] carry sidecar layout mismatch (world %s -> %d, G %s -> %d) — dropping "
                "carried groups", payload.get("world_size"), self.world_size,
                payload["pool"].get("G"), pool.G,
            )
            return False
        pool.load_state_dict(payload["pool"])
        logger.info("[ckpt] carry pool restored: %d groups", pool.size)
        return True

    def _scheduled_lr(self) -> float:
        """Linear warmup over the first ``lr_warmup_ratio`` of optimizer steps, then constant."""
        base = self.cfg.learning_rate
        s, warm = self._lr_step, self._lr_warmup_steps
        if warm > 0 and s < warm:
            return base * (s + 1) / warm
        return base

    def evaluate(self) -> EvalResult:
        """Evaluate with isolated BF16 or the configured live rollout sampler."""
        from .eval import eval_tasks_for_step, run_eval_tasks
        cfg = self.cfg
        tasks = eval_tasks_for_step(cfg, self._global_iter)
        if not cfg.eval_force_bf16:
            self.phase.to_engine()
            logger.info("in-loop eval: live rollout sampler (configured W/A/KV precision)")
            return run_eval_tasks(
                self.engine, self.tokenizer, cfg, tasks,
                rank=self.dp_rank, world_size=self.dp_size, device=self.device, group=self._dp_group,
            )
        from .phase.evaluation import bf16_eval_engine
        with bf16_eval_engine(self) as engine:
            return run_eval_tasks(
                engine, self.tokenizer, cfg, tasks,
                rank=self.dp_rank, world_size=self.dp_size, device=self.device, group=self._dp_group,
            )

    def fit(self) -> None:
        cfg = self.cfg
        from .eval import validate_eval_tasks
        if cfg.eval_steps > 0 or cfg.eval_final_tasks:
            validate_eval_tasks([*cfg.eval_tasks, *cfg.eval_final_tasks])
        logger.info(
            "GRPOTrainer.fit: num_iterations=%d T=%d M=%d G=%d micro=token-budget "
            "lr=%g kl_coef=%g eps=(%.2f, %.2f)",
            cfg.num_iterations, cfg.train_batch_size, cfg.ppo_mini_batch_size,
            cfg.num_generations,
            cfg.learning_rate, cfg.kl_coef, cfg.eps_low, cfg.eps_high,
        )
        if cfg.resume_from:
            # Enter the actor phase before loading: the build leaves the engine resident, and the
            # optimizer bundle is cast onto the params' device, so the two would coexist and OOM.
            self.phase.to_actor()
            self.checkpoint_manager.load_resume(cfg.resume_from)
            ok = self._restore_carry_pool(cfg.resume_from)
            # Every rank reaches this vote (resume is config-uniform), so the collective is
            # matched; the all-or-none drop keeps spread-G's global pool invariant.
            all_ok = all_reduce_min_int(int(ok), self.world_size, self.device)
            if ok and not all_ok:
                logger.warning(
                    "[ckpt] a peer rank failed carry-pool restore — dropping this rank's "
                    "pool too")
                self.collector.carry.groups = []
            if self.metric_files is not None:
                self.metric_files.rewind(self._global_iter)

        self._resolve_phase_and_calibrate()

        final_at_resume = bool(cfg.eval_final_tasks) and self._global_iter >= cfg.num_iterations
        if cfg.eval_steps > 0 or final_at_resume:
            self._maybe_eval(iter_idx=self._global_iter - 1,
                             label="final" if final_at_resume else
                             "pre-train" if self._global_iter == 0 else "resume")
        start_iter = self._global_iter
        for it in range(start_iter, cfg.num_iterations):
            log = self._step(it)
            if self.metric_files is not None:
                self.metric_files.log_step(it, log)
            if self.tracker is not None:
                self.tracker.log(log, step=it)
            self._global_iter = it + 1
            if self._check_divergence(it, log):
                break
            final_eval = bool(cfg.eval_final_tasks) and it + 1 == cfg.num_iterations
            if final_eval or (cfg.eval_steps > 0 and (it + 1) % cfg.eval_steps == 0):
                self._maybe_eval(iter_idx=it, label="final" if final_eval else "iter")
            self.checkpoint_manager.maybe_save(it + 1, sidecars=self._save_carry_pool)
        if self._diverged_reason is None:
            # Report iterations actually run; a resume past num_iterations runs none.
            logger.info("GRPOTrainer.fit: completed %d iterations (%d -> %d).",
                        self._global_iter - start_iter, start_iter, self._global_iter)
        if cfg.save_final:
            self.checkpoint_manager.save_final()
        if self.tracker is not None:
            self.tracker.finish()

    def _check_divergence(self, iter_idx: int, log: dict) -> bool:
        """Feed the monitor; return True on every rank once any rank has diverged."""
        entropy = float(log.get("actor/entropy", 0.0))
        score = float(log.get("critic/score/mean", 0.0))
        resp_len = float(log.get("response_length/mean", 0.0))
        finite = all(
            math.isfinite(float(log.get(k, 0.0)))
            for k in ("actor/entropy", "actor/pg_loss", "critic/score/mean")
        )
        reason = self._divergence_monitor.update(entropy, score, finite, resp_len=resp_len)
        # The monitor sees rank-local metrics; a rank breaking fit() alone would strand its peers at
        # the next collective, so any rank diverging stops all.
        if not all_reduce_max_int(int(reason is not None), self.world_size, self.device):
            return False
        if reason is None:
            reason = "peer rank diverged"
        self._diverged_reason = reason
        logger.warning(
            "GRPOTrainer.fit: DIVERGED at iter %d — %s. Stopping early.", iter_idx, reason
        )
        return True

    def _resolve_phase_and_calibrate(self) -> None:
        self.phase.to_actor()
        self._calibrate_token_budget()

    def _calibrate_token_budget(self) -> None:
        """Set the largest token budget whose full worst-case update step fits with the KV pool freed.
        Probes mutate weights/optimizer/LR step (restored after); verdicts and budget are rank-reduced."""
        import copy

        cfg = self.cfg
        device = self.device
        seq_cap = cfg.max_prompt_length + cfg.max_response_length
        # One worst-case sequence must fit, or the ref precompute below fails to pack.
        self._logp_max_token_len = max(self._logp_max_token_len, seq_cap)
        n = self._batch.train_mini_samples   # post-reshard the probe sizes the world-keyed minibatch
        target = torch.cuda.get_device_properties(device).total_memory * (1.0 - cfg.vram_auto_calibration_margin)

        worst = self._worst_case_minibatch(n, cfg.max_prompt_length, cfg.max_response_length)
        mask = self.actor.build_response_mask(worst.response_lengths, cfg.max_response_length)
        adv = torch.zeros(n, device=device)
        # The grad loop always holds a real [n, max_R] logp_old, so the probe carries one too.
        logp_old = torch.zeros(n, cfg.max_response_length, device=device)
        kl_on = self.ref is not None

        def peak_fits(seqs_per_micro: int) -> bool:
            self._grad_max_token_len = seqs_per_micro * seq_cap
            self._logp_max_token_len = int(self._LOGP_BUDGET_RATIO * self._grad_max_token_len)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                self._run_inner_loop(
                    rollout_batch=worst, advantages=adv, logp_old=logp_old, logp_ref_full=ref,
                    response_mask=mask, max_R=cfg.max_response_length, iter_idx=0,
                    global_tokens=int(mask.sum()),  # probe denom (gradient discarded; just finite)
                    probe=True,
                )
                torch.cuda.synchronize()
                # Reserved, not allocated: the reserved high-water is what actually hits the card.
                ok = torch.cuda.max_memory_reserved(device) <= target
            except torch.cuda.OutOfMemoryError:
                ok = False
                # A rank-local OOM desyncs the probe's world-wide collectives into a watchdog kill;
                # log the rank so that case is identifiable.
                logger.warning(
                    "calibration probe OOM at %d seq/micro (rank %d, reserved %.1f GiB) -- "
                    "a rank-local OOM here desyncs the probe's collectives",
                    seqs_per_micro, self.rank, torch.cuda.memory_reserved(device) / 2**30)
                # The OOM left FSDP2 param groups half-(un)sharded; restore a clean sharded state.
                reset_fsdp2_after_oom(self.actor_module)
            torch.cuda.empty_cache()
            # The search's probe count is data-dependent, so every rank must take the same branch:
            # fits only if it fits on all ranks.
            return bool(all_reduce_min_int(int(ok), self.world_size, device))

        # Snapshot to CPU: deepcopy clones optimizer state on its own device, doubling resident
        # optimizer memory once the moments exist (on resume).
        def _snapshot_to_cpu(obj):
            if torch.is_tensor(obj):
                return obj.detach().to("cpu", copy=True)
            if isinstance(obj, dict):
                return {k: _snapshot_to_cpu(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)(_snapshot_to_cpu(v) for v in obj)
            return copy.deepcopy(obj)
        # Snapshot the local shard: .to("cpu") drops DTensor-ness on some torch builds, and copying a
        # plain tensor back into a DTensor raises.
        def _local_shard(p):
            return p.to_local() if isinstance(p, DTensor) else p
        param_snapshot = [_local_shard(p).detach().to("cpu", copy=True) for p in self.hf_model.parameters()]
        opt_snapshot = _snapshot_to_cpu(self.optimizer.state_dict())
        lr_step_snapshot = self._lr_step
        # Profile with the KV pool released, the state the update runs in.
        self.engine.release_kv()
        # logp_ref is budget-independent and its no-grad peak stays below the grad micro's, so it is
        # computed once for all probes without an OOM guard.
        ref = self._compute_logp_ref(worst, cfg.max_response_length) if kl_on else None
        best = 1
        cleanup_oom: torch.cuda.OutOfMemoryError | None = None

        def restore_probe_state() -> None:
            with torch.no_grad():
                for p, snap in zip(self.hf_model.parameters(), param_snapshot):
                    _local_shard(p).copy_(snap.to(device))
            self.optimizer.load_state_dict(opt_snapshot)
            self._lr_step = lr_step_snapshot

        # Cap the allocator at equal headroom per rank (measured after emptying the cache), so a probe
        # that does not fit OOMs at the same allocation on every rank instead of desyncing on one.
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(device)
        headroom = all_reduce_min_int(
            int(free_b - cfg.vram_auto_calibration_margin * total_b), self.world_size, device)
        cap = min(1.0, (torch.cuda.memory_reserved(device) + max(headroom, 0)) / total_b)
        torch.cuda.set_per_process_memory_fraction(cap, device)
        try:
            # One probe when the full minibatch fits; otherwise binary-search the largest seq/micro.
            if peak_fits(n):
                best = n
            elif not peak_fits(1):
                raise RuntimeError(
                    f"token-budget calibration: even 1 sequence/micro OOMs at "
                    f"max_response_length={cfg.max_response_length}. Reduce "
                    f"train_batch_size*num_generations or max_response_length, or add GPUs."
                )
            else:
                lo, hi = 1, n - 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if peak_fits(mid):
                        best, lo = mid, mid + 1
                    else:
                        hi = mid - 1
        finally:
            # Lift the cap before restoring state; later phases need the full card.
            torch.cuda.set_per_process_memory_fraction(1.0, device)
            try:
                restore_probe_state()
            except torch.cuda.OutOfMemoryError as exc:
                cleanup_oom = exc
                if self.rank == 0:
                    logger.warning(
                        "token-budget calibration cleanup OOMed while restoring "
                        "probe state; releasing KV and treating this probe as infeasible."
                    )
                self.engine.release_kv()
                torch.cuda.empty_cache()
                restore_probe_state()
            self.engine.reload_weights()
            self.hf_model.zero_grad(set_to_none=True)

        feasible = bool(all_reduce_min_int(int(cleanup_oom is None), self.world_size, device))
        if not feasible:
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"token-budget calibration: probe state restore OOMed at "
                f"max_response_length={cfg.max_response_length}. Reduce "
                f"train_batch_size*num_generations or max_response_length, or add GPUs."
            ) from cleanup_oom
        best = all_reduce_min_int(best, self.world_size, device)
        self._grad_max_token_len = best * seq_cap
        self._logp_max_token_len = int(self._LOGP_BUDGET_RATIO * self._grad_max_token_len)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        if self.rank == 0:
            total_gib = torch.cuda.get_device_properties(device).total_memory / (1 << 30)
            target_gib = target / (1 << 30)
            logger.info(
                "token-budget calibration (KV pool freed for the update) | worst case = %d samples x %d tok\n"
                "  VRAM: total %.1f GiB, fit target %.1f GiB (%.0f%% margin kept free)\n"
                "  grad budget : %d tok/micro  = %d seq/micro  -> grad_accum %d micros/minibatch (worst case)\n"
                "  logp budget : %d tok/micro  (%.1fx grad, inference-mode no-grad)",
                n, seq_cap,
                total_gib, target_gib, cfg.vram_auto_calibration_margin * 100,
                self._grad_max_token_len, best, math.ceil(n / best),
                self._logp_max_token_len, self._LOGP_BUDGET_RATIO,
            )

    def _worst_case_minibatch(self, n: int, prompt_len: int, resp_len: int) -> RolloutBatch:
        """``n`` synthetic sequences at the length cap; only the shapes matter."""
        return RolloutBatch(
            prompts=[""] * n, completions=[""] * n, ground_truths=[""] * n,
            prompt_ids=[torch.ones(prompt_len, dtype=torch.long) for _ in range(n)],
            response_ids=[torch.ones(resp_len, dtype=torch.long) for _ in range(n)],
            response_lengths=torch.full((n,), resp_len, dtype=torch.int32),
        )

    def _maybe_eval(self, iter_idx: int, label: str) -> dict:
        result = self.evaluate()
        metrics = result.metrics
        msg = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        logger.info("eval %s iter=%d: %s", label, iter_idx, msg)
        # The pre-train pass runs at iter -1, and wandb steps start at 0.
        step = max(iter_idx, 0)
        if self.metric_files is not None:
            self.metric_files.log_eval(step, label, metrics, result.problems)
        if self.tracker is not None:
            self.tracker.log({f"eval/{k}": v for k, v in metrics.items()}, step=step)
        return metrics

    def _step(self, iter_idx: int) -> dict:
        cfg = self.cfg
        timings: dict[str, float] = {}
        t_step_start = time.time()

        # Per-iteration reseed so a resumed run reproduces without replaying; keyed on dp_rank so
        # tp-peers sample identically.
        self.engine.reseed(rollout_iteration_seed(cfg.seed, self.dp_rank, iter_idx))

        t0 = time.time()
        self.phase.to_engine()
        timings["switch_to_engine"] = time.time() - t0
        timings["resync"] = self.phase.last_resync_s
        t0 = time.time()
        result = self.collector.collect(iter_idx)
        timings["rollout"] = time.time() - t0
        # A rollout skip is rank-local, but downstream collectives must stay in lockstep, so if any
        # rank skips, all do.
        if result is not None:
            rollout_batch, rewards = result
            max_R = int(rollout_batch.response_lengths.max().item()) if len(rollout_batch) > 0 else 0
        else:
            rollout_batch = rewards = None
            max_R = 0
        if all_reduce_max_int(int(result is None or max_R == 0), self.world_size, self.device):
            if result is None or max_R == 0:
                logger.warning(
                    "iter %d: rollout skipped (local: drew_batch=%s, max_R=%d)",
                    iter_idx, result is not None, max_R,
                )
            self.phase.to_actor()
            return {"iter": iter_idx, "skipped": True}

        t0 = time.time()
        self.phase.to_actor()
        timings["switch_to_actor"] = time.time() - t0

        # Gather the full rollout, compute global group advantages, and take this rank's
        # seqlen-balanced whole-group 1/world slice.
        t0 = time.time()
        g_batch, g_rewards = gather_global_rollout(
            rollout_batch, rewards, dp_size=self.dp_size, tp_size=self.tp_size,
            world_size=self.world_size, group=None,
        )
        if self._batch.spread_g:
            # spread_g gathers block-major [dp, T, G//dp]; deinterleave to prompt-major [T, G] so each
            # advantage group holds one prompt's G completions.
            g_batch, g_rewards = deinterleave_spread_g(
                g_batch, g_rewards, self.dp_size, cfg.num_generations
            )
        g_adv = compute_grpo_outcome_advantage(g_rewards, cfg.num_generations, eps=cfg.group_eps)
        my_groups = balanced_partition(g_batch, cfg.num_generations, self.world_size, self.rank)
        rollout_batch = g_batch.select_groups(my_groups, cfg.num_generations)
        G = cfg.num_generations
        # g_rewards is on CPU when gathered but on CUDA at world==1, so index on its own device.
        flat = torch.tensor([g * G + j for g in my_groups for j in range(G)],
                            dtype=torch.long, device=g_rewards.device)
        advantages = g_adv.index_select(0, flat).to(self.device)
        # The loss normalizes by the full batch's response tokens, not this rank's.
        global_tokens = int(g_batch.response_lengths.sum())
        max_R = int(rollout_batch.response_lengths.max().item()) if len(rollout_batch) > 0 else 0
        timings["reshard"] = time.time() - t0

        # logp_old is always recomputed as the pi_prox anchor (decoupled PPO); "tis" adds a truncated
        # behavior-IS weight below.
        behavior = (
            self._pad_behavior_logprobs(rollout_batch, max_R)
            if cfg.rollout_correction != "none" or cfg.log_behavior_logprobs else None
        )
        t0 = time.time()
        logp_old, response_mask = self._compute_logp_old(rollout_batch, max_R)
        timings["old_log_prob"] = time.time() - t0

        tis_weight = None
        partial_stats = self.collector.last_partial_stats if cfg.partial_rollout else None
        if behavior is not None:
            # probs_diff = masked mean |logp_prox - logp_behav| is the off-policy dose; under "tis" the
            # same ratio becomes the per-token weight sg[min(pi_prox/pi_behav, C)].
            ratio = (logp_old - behavior).exp()
            partial_stats = dict(partial_stats or {})
            if cfg.rollout_correction == "tis":
                tis_weight = ratio.clamp(max=cfg.tis_clip)
            mask_f = response_mask.to(logp_old.dtype)
            diff = ((logp_old - behavior).abs() * mask_f).sum() / mask_f.sum().clamp_min(1)
            partial_stats["probs_diff"] = float(diff)
            # Fraction of tokens where the clip stops the IS weight from correcting.
            clipped = (ratio > cfg.tis_clip).to(mask_f.dtype) * mask_f
            partial_stats["tis_clipped_frac"] = float(clipped.sum() / mask_f.sum().clamp_min(1))
            # Per-trajectory signed log importance weight.
            delta_lp = logp_old - behavior
            logw = (delta_lp * mask_f).sum(dim=-1)
            partial_stats["logw_mean"] = float(logw.mean())
            partial_stats["logw_p95"] = float(logw.abs().quantile(0.95))

        logp_ref_full = None
        if self.ref is not None:
            t0 = time.time()
            logp_ref_full = self._compute_logp_ref(rollout_batch, max_R)
            timings["ref"] = time.time() - t0

        t0 = time.time()
        sums, sums_n, last_grad_norm = self._run_inner_loop(
            rollout_batch=rollout_batch,
            advantages=advantages,
            logp_old=logp_old,
            logp_ref_full=logp_ref_full,
            response_mask=response_mask,
            max_R=max_R,
            iter_idx=iter_idx,
            global_tokens=global_tokens,
            tis_weight=tis_weight,
        )
        timings["update_actor"] = time.time() - t0
        timings["step"] = time.time() - t_step_start

        log = self.metric.record_step(
            sums=sums, sums_n=sums_n,
            rewards=g_rewards, advantages=g_adv,
            rollout_batch=g_batch, timings=timings,
            last_grad_norm=last_grad_norm,
            last_unparseable_frac=self.collector.last_unparseable_frac,
            last_budget_abandoned=self.collector.last_budget_abandoned,
            partial_stats=partial_stats,
        )
        logger.info(self.metric.format_step(log, iter_idx))
        return log

    def _synced_logp_chunks(self, rollout_batch) -> int:
        """Rank-synced chunk count for a no-grad logp pass: each chunk all-gathers lm_head, and per-rank
        counts can differ after the reshard, which would hang NCCL."""
        seqlens = [
            int(rollout_batch.prompt_ids[i].numel()) + int(rollout_batch.response_lengths[i])
            for i in range(len(rollout_batch))
        ]
        return all_reduce_max_int(
            num_token_micro_batches(seqlens, self._logp_max_token_len),
            self.world_size, self.device,
        )

    def _compute_logp_old(self, rollout_batch, max_R: int) -> tuple[Tensor, Tensor]:
        """No-grad ``logp_old``, computed in eval() so the checkpointing wrapper's training-gated
        forward matches the autograd forward."""
        self.hf_model.eval()
        logp_old, response_mask = self.actor.forward_logprobs(
            prompt_ids_list=rollout_batch.prompt_ids,
            response_ids_list=rollout_batch.response_ids,
            response_lengths=rollout_batch.response_lengths,
            max_R=max_R,
            max_token_len=self._logp_max_token_len,
            force_num_micro=self._synced_logp_chunks(rollout_batch),
        )
        logp_old = logp_old.detach()
        self.hf_model.train()
        return logp_old, response_mask

    def _compute_logp_ref(self, rollout_batch, max_R: int) -> Tensor:
        """Per-token reference logprobs over the full rollout."""
        return self.ref.forward_logprobs(
            prompt_ids=rollout_batch.prompt_ids,
            response_ids=rollout_batch.response_ids,
            response_lengths=rollout_batch.response_lengths,
            max_R=max_R,
            max_token_len=self._logp_max_token_len,
            force_num_micro=self._synced_logp_chunks(rollout_batch),
        )

    def _pad_behavior_logprobs(self, rollout_batch, max_R: int) -> Tensor:
        """Behavior logprobs zero-padded to ``[n, max_R]``. Raises on NaN: an unwritten ``token_logprobs``
        slot in the response slice means the emit path missed a commit site."""
        lps = rollout_batch.behavior_logprobs
        if lps is None:
            raise RuntimeError(
                "behavior logprobs are required (rollout_correction or log_behavior_logprobs) "
                "but the rollout carries none — collector/engine recording is mis-wired."
            )
        n = len(rollout_batch)
        out = torch.zeros(n, max_R, dtype=torch.float32, device=self.device)
        for i, lp in enumerate(lps):
            L = int(lp.numel())
            R = int(rollout_batch.response_lengths[i])
            if L != R:
                raise RuntimeError(
                    f"behavior_logprobs length mismatch at row {i}: {L} logprobs for {R} "
                    "response tokens — a carry pool recorded under a different "
                    "rollout_correction leaks zero/misaligned behavior densities."
                )
            if L:
                out[i, :L] = lp.to(self.device)
        if not torch.isfinite(out).all():
            raise RuntimeError("behavior_logprobs contain non-finite values (NaN sentinel leak)")
        return out

    def _run_inner_loop(
        self,
        rollout_batch,
        advantages: Tensor,
        logp_old: Tensor,
        logp_ref_full: Tensor | None,
        response_mask: Tensor,
        max_R: int,
        iter_idx: int,
        global_tokens: int,
        probe: bool = False,
        tis_weight: Tensor | None = None,
    ) -> tuple[dict, int, float]:
        """``ppo_epochs`` x minibatch update, one optimizer step per minibatch. ``probe`` (calibration only)
        stops the micro loop once reserved memory plateaus on all ranks; its gradient is partial."""
        cfg = self.cfg
        b = self._batch
        # HF gradient checkpointing is gated on model.training.
        self.hf_model.train()
        sums = {k: 0.0 for k in (
            "pg_loss", "kl_term", "clip_frac", "clip_frac_lower",
            "ratio_mean", "ratio_max", "approx_kl",
            "advantage_abs_mean", "entropy",
        )}
        sums_n = 0
        last_grad_norm = 0.0
        G = cfg.num_generations
        n_groups = len(rollout_batch) // G
        mini_groups = b.train_mini_prompts_per_rank  # partition is world-keyed post-reshard
        for _epoch in range(b.ppo_epochs):
            # Contiguous minibatches over prompt groups (rollout is prompt-major); a short final one
            # steps on fewer rows.
            for g0 in range(0, n_groups, mini_groups):
                g1 = min(g0 + mini_groups, n_groups)
                s, e = g0 * G, g1 * G
                mb_rollout = rollout_batch.select_groups(list(range(g0, g1)), G)
                mb_adv = advantages[s:e]
                mb_logp_old = logp_old[s:e]
                mb_mask = response_mask[s:e]
                mb_ref = logp_ref_full[s:e] if logp_ref_full is not None else None
                mb_tis = tis_weight[s:e] if tis_weight is not None else None
                # Per-micro token-mean loss scaled by micro_tokens * world / global_tokens, so the FSDP
                # world average equals the summed token loss over global_tokens.
                token_denom = global_tokens / self.world_size
                # Every rank must issue the same number of per-micro grad all-reduces (no no_sync).
                mb_seqlens = [
                    int(mb_rollout.prompt_ids[i].numel()) + int(mb_rollout.response_lengths[i])
                    for i in range(len(mb_rollout))
                ]
                force_nm = all_reduce_max_int(
                    num_token_micro_batches(mb_seqlens, self._grad_max_token_len),
                    self.world_size, self.device,
                )
                prev_reserved, stable = -1, 0
                for micro in iter_micro_batches(
                    rollout_batch=mb_rollout,
                    advantages=mb_adv,
                    logp_old=mb_logp_old,
                    response_mask=mb_mask,
                    device=self.device,
                    logp_ref=mb_ref,
                    max_token_len=self._grad_max_token_len,
                    force_num_micro=force_nm,
                    tis_weight=mb_tis,
                ):
                    sums_n += self._micro_step(micro, max_R, token_denom, sums)
                    if probe:
                        torch.cuda.synchronize()
                        r = torch.cuda.max_memory_reserved(self.device)
                        stable = stable + 1 if r <= prev_reserved else 0
                        prev_reserved = max(prev_reserved, r)
                        # Each micro all-gathers lm_head, so break only once every rank has seen 3
                        # non-growing micros (the peak ramps during warmup and can jump after a false flat).
                        if all_reduce_min_int(int(stable >= 3), self.world_size, self.device):
                            break
                last_grad_norm = self._optimizer_step(iter_idx, last_grad_norm)
        return sums, sums_n, last_grad_norm

    def _micro_step(self, micro, max_R, token_denom, sums) -> int:
        """One micro-batch forward, loss and scaled backward; accumulates metric sums and returns 1."""
        cfg = self.cfg
        # The forward pads only to the micro's longest response; logp/entropy are zero-padded back
        # to max_R for the masked loss.
        micro_max_R = max(1, int(micro.response_lengths.max()))
        logp_new, _mask, entropy_per_tok = self.actor.forward_logprobs_grad(
            prompt_ids_list=micro.prompt_ids,
            response_ids_list=micro.response_ids,
            response_lengths=micro.response_lengths,
            max_R=micro_max_R,
            return_entropy=True,
        )
        if micro_max_R < max_R:
            tail = (0, max_R - micro_max_R)
            logp_new = torch.nn.functional.pad(logp_new, tail)
            entropy_per_tok = torch.nn.functional.pad(entropy_per_tok, tail)
        pg_loss, metrics = compute_policy_loss(
            logp_new=logp_new,
            logp_old=micro.logp_old,           # pi_prox recompute
            advantages=micro.advantages,
            response_mask=micro.response_mask,
            eps_low=cfg.eps_low,
            eps_high=cfg.eps_high,
            dual_clip_c=cfg.dual_clip_c,
            tis_weight=micro.tis_weight,
        )
        with torch.no_grad():
            mask_f = micro.response_mask.to(logp_new.dtype)
            n_valid = mask_f.sum().clamp_min(1)
            entropy_token_mean = (entropy_per_tok * mask_f).sum() / n_valid
            adv_abs_mean = (micro.advantages.abs().expand_as(mask_f) * mask_f).sum() / n_valid
        sums["pg_loss"] += float(pg_loss.detach().item())
        sums["clip_frac"] += float(metrics["clip_fraction"].detach().item())
        sums["clip_frac_lower"] += float(metrics["clip_fraction_lower"].detach().item())
        sums["ratio_mean"] += float(metrics["ratio_mean"].detach().item())
        sums["ratio_max"] += float(metrics["ratio_max"].detach().item())
        sums["approx_kl"] += float(metrics["approx_kl"].detach().item())
        sums["advantage_abs_mean"] += float(adv_abs_mean.detach().item())
        sums["entropy"] += float(entropy_token_mean.detach().item())
        if micro.logp_ref is not None:
            kl_term = kl_loss_term(micro.logp_ref, logp_new, micro.response_mask, micro.tis_weight)
            sums["kl_term"] += float(kl_term.detach().item())
            loss = pg_loss + cfg.kl_coef * kl_term
        else:
            loss = pg_loss
        backward_scale = micro.response_mask.sum().clamp_min(1) / token_denom
        (loss * backward_scale).backward()
        return 1

    def _optimizer_step(self, iter_idx: int, last_grad_norm: float) -> float:
        """Clip, step and refresh the engine view; skips the step on a non-finite grad norm so a single
        NaN never reaches the weights."""
        cfg = self.cfg
        trainable = [p for p in self.hf_model.parameters() if p.requires_grad]
        # Grads are already world-averaged (FSDP reduce-scatter for the body, _AllReduceMeanGrad for
        # lm_head); the logged norm is pre-clip.
        from .distributed.fsdp import fsdp2_clip_grad_norm_
        gn = fsdp2_clip_grad_norm_(trainable, cfg.max_grad_norm)
        last_grad_norm = float(gn.detach().item() if torch.is_tensor(gn) else float(gn))
        if not torch.isfinite(gn):
            logger.warning(
                "iter %d: non-finite grad_norm %s; skipping optimizer.step()",
                iter_idx, gn,
            )
            self.optimizer.zero_grad()
            return last_grad_norm
        sched_lr = self._scheduled_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = sched_lr
        self.optimizer.step()
        self.optimizer.zero_grad()
        self._lr_step += 1
        # Refresh the engine's fused QKV / gate-up snapshots in place so the
        # inference view stays linked to live weights after optimizer.step().
        self.engine.reload_weights()
        return last_grad_norm

    def shutdown(self) -> None:
        self.engine.shutdown()
