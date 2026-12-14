"""Named CUDA graph capture/replay registry; callers own the fixed-address input buffers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from kv4rl.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class GraphEntry:
    name: str
    graph: torch.cuda.CUDAGraph
    output: Any


class CUDAGraphRuntime:
    """One instance per engine; ``tp_ctx`` is the model's TP comm
    handle (``begin_capture`` / ``end_capture``) or ``None`` on single-GPU.
    """

    def __init__(
        self,
        *,
        tp_ctx: Any | None = None,
        default_warmups: int = 2,
    ):
        self._tp_ctx = tp_ctx
        self._default_warmups = default_warmups
        self._entries: dict[str, GraphEntry] = {}
        # One allocator pool shared by every graph of a capture round, so capture temporaries are
        # reused across graphs instead of retained per graph.
        self._pool = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None
        # Reused across captures: the caching allocator pins freed blocks to their stream, so a
        # fresh stream per capture would strand each warmup's allocations.
        self._warmup_stream = torch.cuda.Stream() if torch.cuda.is_available() else None

    def capture(self, name: str, forward_fn: Callable[[], Any]) -> bool:
        """Capture + register; True on success, False on logged failure.
        Already-captured names are a no-op."""
        if name in self._entries:
            return True
        if not torch.cuda.is_available():
            return False

        try:
            self._capture_one(name, forward_fn)
            return True
        except Exception as exc:
            logger.warning("CUDA graph capture failed for %r: %s", name, exc)
            return False

    def replay(self, name: str) -> Any:
        entry = self._entries[name]
        entry.graph.replay()
        return entry.output

    def reset(self) -> None:
        """Release all captured graphs."""
        for entry in self._entries.values():
            try:
                entry.graph.reset()
            except Exception:
                pass
        self._entries.clear()

    def _capture_one(self, name: str, forward_fn: Callable[[], Any]) -> None:
        stream = self._warmup_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(self._default_warmups):
                forward_fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        tp_active = False
        try:
            if self._tp_ctx is not None:
                self._tp_ctx.begin_capture()
                tp_active = True
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                output = forward_fn()
            self._entries[name] = GraphEntry(name=name, graph=graph, output=output)
            if tp_active:
                self._tp_ctx.end_capture()
                tp_active = False
        except Exception:
            if tp_active:
                try:
                    self._tp_ctx.end_capture()
                except Exception:
                    pass
            raise


def get_tail_bucket_sizes(batch_size: int) -> list[int]:
    """Decode capture widths below ``batch_size``: stride 1 to 16, 4 to 64, 8 to 256, 16 above.
    A dense low end avoids row-padding waste on small off-bucket counts."""
    candidates = (
        *range(1, 17),
        *range(16, min(batch_size, 64), 4),
        *range(64, min(batch_size, 256), 8),
        *range(256, batch_size, 16),
    )
    return sorted({s for s in candidates if 0 < s < batch_size})
