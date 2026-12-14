"""``torchrun --nproc_per_node=N -m kv4rl.rlvr.main`` entry point."""

from __future__ import annotations

import os
import sys

# Must precede any torch import — fragmentation between engine KV pool and autograd activations.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from transformers import HfArgumentParser

from .builder import build_trainer
from .config import GRPOConfig


def main() -> int:
    parser = HfArgumentParser(GRPOConfig)
    cfg, = parser.parse_args_into_dataclasses()
    trainer = build_trainer(cfg)
    try:
        trainer.fit()
    finally:
        trainer.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
