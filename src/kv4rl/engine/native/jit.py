"""Build-on-demand loading for the engine's CUDA extensions."""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from kv4rl.logging import get_logger

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
CUTLASS_DIR = Path(os.environ.get("KV4RL_CUTLASS_DIR", REPO_ROOT / "third_party" / "cutlass"))
VLLM_CSRC_DIR = Path(os.environ.get("KV4RL_VLLM_CSRC_DIR",
                                    REPO_ROOT / "third_party" / "vllm" / "csrc"))


@dataclass
class Extension:
    """One JIT-built CUDA extension: load the matching cached ``.so``, else compile it."""

    name: str
    sources: Sequence[Path]
    # A thunk so that listing an absent ``csrc`` fails at load time, not at import.
    hash_inputs: Callable[[], Sequence[Path]]
    host_flags: Sequence[str]
    cuda_flags: Sequence[str]
    op: str
    include_paths: Sequence[Path] = ()
    # Checked up front so a missing directory is named instead of surfacing as an nvcc include error.
    required_dirs: Sequence[Path] = ()
    # Appended to the "compiling" log line, for builds long enough to look hung.
    hint: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)

    def build_dir(self) -> Path:
        """Cache directory keyed by a hash of ``hash_inputs`` and the flags.

        The cached-``.so`` path bypasses torch's staleness checks, so the key must cover every input.
        """
        digest = hashlib.sha256()
        for source in self.hash_inputs():
            digest.update(source.read_bytes())
        digest.update(" ".join(list(self.host_flags) + list(self.cuda_flags)).encode())
        return (Path(os.environ.get("KV4RL_CACHE_DIR", str(Path.home() / ".cache" / "kv4rl")))
                / "torch_extensions" / f"{self.name}-{digest.hexdigest()[:12]}")

    def ready(self) -> bool:
        ns = getattr(torch.ops, self.name, None)
        return ns is not None and hasattr(ns, self.op)

    def load(self, register_fakes: Callable[[], None] | None = None) -> None:
        """Make the ops reachable, compiling them first if no cached build matches."""
        if self.ready():
            return
        with self.lock:
            if self.ready():
                return
            for path in self.required_dirs:
                if not path.is_dir():
                    raise RuntimeError(f"{self.name} needs {path}, which is not a directory")
            build_dir = self.build_dir()
            if self._load_cached(build_dir):
                logger.info("loaded cached %s from %s", self.name, build_dir)
            else:
                self._compile(build_dir)
            if not self.ready():
                raise RuntimeError(f"{self.name} built but {self.name}::{self.op} is missing")
            if register_fakes is not None:
                register_fakes()

    def _load_cached(self, build_dir: Path) -> bool:
        """Load the pre-built ``.so`` directly, bypassing the FileBaton lock."""
        so_path = build_dir / f"{self.name}.so"
        if not so_path.exists():
            return False
        try:
            torch.ops.load_library(str(so_path))
            return self.ready()
        except Exception as exc:
            logger.warning("cached .so load failed (%s): %s", so_path, exc)
            return False

    def _compile(self, build_dir: Path) -> None:
        from torch.utils.cpp_extension import load

        build_dir.mkdir(parents=True, exist_ok=True)
        # Logged because torch targets this arch list when the extension passes no ``-gencode``.
        logger.info("compiling %s (arch=%s, build=%s)%s", self.name,
                    os.environ.get("TORCH_CUDA_ARCH_LIST", "<auto>"), build_dir, self.hint)
        load(
            name=self.name,
            sources=[str(p) for p in self.sources],
            build_directory=str(build_dir),
            extra_include_paths=[str(p) for p in self.include_paths],
            extra_cflags=list(self.host_flags),
            extra_cuda_cflags=list(self.cuda_flags),
            is_python_module=False,
            verbose=False,
        )
