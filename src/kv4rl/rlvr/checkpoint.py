"""Resume and export checkpoints for the RLVR runtime."""

from __future__ import annotations

import random
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from kv4rl.logging import get_logger

from .distributed.fsdp import fsdp2_full_state_dict, fsdp2_load_full_state_dict

logger = get_logger(__name__)

# Written into a bundle only once every rank's files are in place, so a directory without it (a kill
# mid-save) is never taken for a checkpoint to resume from or for a finished export.
COMPLETE_MARKER = "complete"


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def load_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        # One state per visible device: restoring onto a different device count would pair ranks
        # with the wrong streams, so a mesh-changing resume keeps its own CUDA RNG.
        saved = state["torch_cuda"]
        if len(saved) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved)
        else:
            logger.warning("resume: %d saved CUDA RNG states against %d devices, keeping this run's",
                        len(saved), torch.cuda.device_count())


def _resume_shard_path(ckpt_dir: Path, base: str) -> Path | None:
    """This rank's ``{base}_rank{r}.pt``, or None if absent."""
    p = ckpt_dir / f"{base}_rank{dist.get_rank()}.pt"
    return p if p.exists() else None


def _atomic_save(obj, path: Path) -> None:
    """tmp+rename, so a kill mid-write never leaves a truncated file for the next resume."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def rotate_old_checkpoints(base_dir: Path, max_keep: int) -> None:
    """Keep the newest ``max_keep`` ``checkpoint-{N}/`` dirs by integer step; non-numeric names are untouched."""
    if max_keep <= 0:
        return
    candidates: list[tuple[int, Path]] = []
    for entry in base_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith("checkpoint-"):
            continue
        try:
            step = int(entry.name[len("checkpoint-"):])
        except ValueError:
            continue
        candidates.append((step, entry))
    candidates.sort(key=lambda x: x[0])
    excess = len(candidates) - max_keep
    if excess <= 0:
        return
    for _, victim in candidates[:excess]:
        shutil.rmtree(victim, ignore_errors=True)
        logger.info("rotated old checkpoint: %s", victim)


# Files only a resume reads; the carry sidecar is written by the trainer.
_RESUME_ONLY_GLOBS = ("optimizer_rank*.pt", "carry_rank*.pt")


def prune_old_resume_state(base_dir: Path, keep_step: int) -> None:
    """Strip resume-only files from every ``checkpoint-{N}/`` except ``keep_step``'s, which must be durable.
    Pruned bundles still load as HF dirs; ``extra_rank{r}`` stays to record iteration and prompt position."""
    freed = 0
    for entry in base_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith("checkpoint-"):
            continue
        try:
            step = int(entry.name[len("checkpoint-"):])
        except ValueError:
            continue
        if step == keep_step:
            continue
        for pattern in _RESUME_ONLY_GLOBS:
            for path in entry.glob(pattern):
                freed += path.stat().st_size
                path.unlink()
    if freed:
        logger.info("[ckpt] pruned resume state below checkpoint-%d (%.1f GiB)",
                    keep_step, freed / 1024 ** 3)


class CheckpointManager:
    """Resume bundles (weights, optimizer, RNG, trainer state) every ``save_steps``, and a one-shot
    ``final/`` export; the trainer's state schema round-trips through the getter/setter pair."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        tokenizer: Any,
        base_dir: str | Path,
        save_steps: int,
        max_ckpt_to_keep: int,
        trainer_state_getter: Callable[[], dict],
        trainer_state_setter: Callable[[dict], None],
        fsdp_mesh: Any,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.tokenizer = tokenizer
        self.base_dir = Path(base_dir)
        self.save_steps = int(save_steps)
        self.max_ckpt_to_keep = int(max_ckpt_to_keep)
        self._get_state = trainer_state_getter
        self._set_state = trainer_state_setter
        self.fsdp_mesh = fsdp_mesh

    def maybe_save(self, step: int, sidecars: Callable[[Path], None] | None = None) -> Path | None:
        if self.save_steps <= 0 or step <= 0:
            return None
        if step % self.save_steps != 0:
            return None
        return self.save_resume(step, sidecars)

    def save_resume(self, step: int, sidecars: Callable[[Path], None] | None = None) -> Path:
        """``sidecars`` writes this rank's extra resume files into the bundle before it is marked
        complete. Older bundles lose their resume state only after that, so the newest complete bundle
        can always be resumed from."""
        ckpt_dir = self.base_dir / f"checkpoint-{step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._save_resume_bundle(ckpt_dir)
        if sidecars is not None:
            sidecars(ckpt_dir)
        # Ranks != 0 return from the gather while rank 0 may still be writing; wait for every shard
        # before rank 0 marks the bundle and prunes older bundles' resume state.
        dist.barrier()
        if dist.get_rank() == 0:
            (ckpt_dir / COMPLETE_MARKER).touch()
            rotate_old_checkpoints(self.base_dir, self.max_ckpt_to_keep)
            prune_old_resume_state(self.base_dir, step)
        logger.info("[ckpt] resume saved -> %s", ckpt_dir)
        return ckpt_dir

    def save_final(self) -> Path:
        final_dir = self.base_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        self._save_export_bundle(final_dir)
        # Ranks != 0 return from the gather early; without the barrier they tear down NCCL while
        # rank 0 still waits on the collective.
        dist.barrier()
        if dist.get_rank() == 0:
            (final_dir / COMPLETE_MARKER).touch()
        logger.info("[ckpt] export saved -> %s", final_dir)
        return final_dir

    def load_resume(self, path: str | Path) -> None:
        ckpt_dir = Path(path)
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"resume path is not a directory: {ckpt_dir}")
        self._load_resume_bundle(ckpt_dir)
        logger.info("[ckpt] resumed from %s", ckpt_dir)

    def _save_resume_bundle(self, ckpt_dir: Path) -> None:
        self._save_full_weights(ckpt_dir)

        rank = dist.get_rank()
        _atomic_save(self.optimizer.state_dict(), ckpt_dir / f"optimizer_rank{rank}.pt")

        extra: dict[str, Any] = {
            "rng": get_rng_state(),
            "trainer_state": self._get_state() or {},
        }
        _atomic_save(extra, ckpt_dir / f"extra_rank{rank}.pt")

        self.tokenizer.save_pretrained(ckpt_dir)
        self._save_hf_configs(ckpt_dir)

    def _save_hf_configs(self, ckpt_dir: Path) -> None:
        """Write config.json (+ generation_config.json) so the bundle loads directly as an HF directory."""
        self.model.config.save_pretrained(ckpt_dir)
        if self.model.generation_config is not None:
            self.model.generation_config.save_pretrained(ckpt_dir)

    def _save_full_weights(self, ckpt_dir: Path) -> None:
        # Gathered to rank 0 and written in save_pretrained's model.safetensors format.
        sd = fsdp2_full_state_dict(self.model)
        if dist.get_rank() == 0:
            # tmp+rename like _atomic_save; safetensors writes to the exact path it is given.
            path = ckpt_dir / "model.safetensors"
            tmp = path.with_suffix(path.suffix + ".tmp")
            save_file({k: v.contiguous() for k, v in sd.items()}, str(tmp))
            tmp.replace(path)

    def _load_resume_bundle(self, ckpt_dir: Path) -> None:
        self._load_full_weights(ckpt_dir)

        opt_path = _resume_shard_path(ckpt_dir, "optimizer")
        if opt_path is None:
            # A fresh optimizer would continue with no moments or step count yet look like a clean resume.
            raise FileNotFoundError(
                f"no optimizer state in {ckpt_dir}: only the newest bundle keeps it. Resume from "
                f"the newest checkpoint-<step> directory, or warm-start from these weights with "
                f"MODEL_NAME={ckpt_dir}")
        state = torch.load(opt_path, map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(state)

        extra_path = _resume_shard_path(ckpt_dir, "extra")
        if extra_path is not None:
            extra = torch.load(extra_path, map_location="cpu", weights_only=False)
            if "rng" in extra:
                load_rng_state(extra["rng"])
            trainer_state = extra.get("trainer_state") or {}
            if trainer_state:
                self._set_state(trainer_state)

    def _load_full_weights(self, ckpt_dir: Path) -> None:
        state = self._read_full_state_dict(ckpt_dir) if dist.get_rank() == 0 else {}
        fsdp2_load_full_state_dict(self.model, state, mesh=self.fsdp_mesh)
        logger.info("[ckpt] loaded full weights (fsdp) -> %s", ckpt_dir)

    @staticmethod
    def _read_full_state_dict(ckpt_dir: Path) -> dict[str, torch.Tensor]:
        single = ckpt_dir / "model.safetensors"
        if single.exists():
            return load_file(str(single))
        raise FileNotFoundError(f"no model.safetensors in {ckpt_dir}")

    def _save_export_bundle(self, final_dir: Path) -> None:
        self._save_full_weights(final_dir)
        self.tokenizer.save_pretrained(final_dir)
        self._save_hf_configs(final_dir)
