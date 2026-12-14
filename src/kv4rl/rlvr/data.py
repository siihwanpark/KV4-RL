"""Math datasets and the prompt format shared by training and evaluation."""

from __future__ import annotations

from typing import Iterator

# verl ``math_dataset.py`` instruction, shared by training and every eval task; the reward expects ``\boxed{}``.
BOXED_INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def to_prompt_ids(tokenizer, text: str) -> list[int]:
    """Raw-text encoding (no chat template) shared by the rollout and every evaluator."""
    return tokenizer.encode(text, add_special_tokens=False)


class PromptStream(Iterator[tuple[str, str]]):
    """Deterministic, checkpointable prompt stream stride-sharded by rank. Only the yield count is
    saved: epoch permutations are a pure function of the seed, so restore replays them."""

    def __init__(self, examples: list[tuple[str, str]], *, seed: int = 42,
                 shuffle: bool = True, rank: int = 0, world_size: int = 1):
        import torch

        if not 0 <= rank < world_size:
            raise ValueError(f"rank={rank} not in [0, world_size={world_size})")
        self.examples = examples
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self._generator = torch.Generator().manual_seed(self.seed)
        self._epoch_indices: list[int] = []
        self._position = 0
        self.count = 0

    def __iter__(self):
        return self

    def _next_epoch(self) -> None:
        import torch

        n = len(self.examples)
        order = (torch.randperm(n, generator=self._generator).tolist()
                 if self.shuffle else list(range(n)))
        self._epoch_indices = order[self.rank::self.world_size]
        self._position = 0

    def __next__(self) -> tuple[str, str]:
        if not self.examples:
            raise StopIteration
        if self._position >= len(self._epoch_indices):
            self._next_epoch()
        idx = self._epoch_indices[self._position]
        self._position += 1
        self.count += 1
        return self.examples[idx]

    def state_dict(self) -> dict:
        return {
            "version": 1, "count": int(self.count), "seed": self.seed,
            "shuffle": self.shuffle, "rank": self.rank,
            "world_size": self.world_size, "num_examples": len(self.examples),
        }

    def load_state_dict(self, state: dict) -> None:
        signature = (self.seed, self.shuffle, self.rank, self.world_size, len(self.examples))
        saved = (int(state["seed"]), bool(state["shuffle"]), int(state["rank"]),
                 int(state["world_size"]), int(state["num_examples"]))
        if saved != signature:
            raise ValueError(f"prompt stream layout changed: saved={saved}, current={signature}")
        self.seek(int(state["count"]))

    def seek(self, count: int) -> None:
        import torch

        if count < 0:
            raise ValueError(f"negative prompt stream position: {count}")
        self._generator = torch.Generator().manual_seed(self.seed)
        self._epoch_indices = []
        self._position = 0
        self.count = 0
        for _ in range(count):
            next(self)


def prompts_iter(
    examples: list[tuple[str, str]],
    seed: int = 42,
    shuffle: bool = True,
    rank: int = 0,
    world_size: int = 1,
) -> PromptStream:
    """Cycle ``examples`` indefinitely, stride-sharded by rank over a shuffle order shared by all ranks."""
    return PromptStream(examples, seed=seed, shuffle=shuffle,
                        rank=rank, world_size=world_size)


# Loaders return [(prompt with instruction, bare ground truth)].


def load_dapo_math(split: str = "train") -> list[tuple[str, str]]:
    """DAPO-Math, English subset; ``prompt`` is the bare problem (the ``Answer:`` wrapper is dropped)."""
    from datasets import load_dataset

    ds = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split=split)

    examples: list[tuple[str, str]] = []
    for row in ds:
        question = (row.get("prompt") or "").strip()
        gt = str(row.get("solution") or "").strip()
        if not question or not gt:
            continue
        examples.append((question + " " + BOXED_INSTRUCTION, gt))
    return examples


def load_math500(max_examples: int | None = None) -> list[tuple[str, str]]:
    """Canonical MATH-500 only, never a substitute set; 0/None selects the full set."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    examples = [
        (row["problem"].strip() + " " + BOXED_INSTRUCTION, str(row["answer"]).strip()) for row in ds
    ]
    if max_examples:
        examples = examples[:max_examples]
    return examples


def load_aime2024(max_examples: int | None = None) -> list[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    examples = [
        (row["Problem"].strip() + " " + BOXED_INSTRUCTION, str(row["Answer"]).strip())
        for row in ds
    ]
    return examples[:max_examples] if max_examples else examples


def load_aime2025(max_examples: int | None = None) -> list[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("yentinglin/aime_2025", split="train")
    examples = [
        (row["problem"].strip() + " " + BOXED_INSTRUCTION, str(row["answer"]).strip())
        for row in ds
    ]
    return examples[:max_examples] if max_examples else examples
