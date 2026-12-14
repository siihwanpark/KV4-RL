"""Per-rank weight sharding for tensor-parallel rollout, following vLLM's Qwen3 layout."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import torch


@dataclass(frozen=True)
class ShardRule:
    kind: Literal["column", "row", "vocab", "replicate"]


@dataclass
class ShardPlan:
    rules: dict[str, ShardRule]
    tp_size: int

    def slice_for_rank(self, name: str, full: torch.Tensor, tp_rank: int) -> torch.Tensor:
        rule = self._rule_for(name)
        if rule.kind == "replicate" or self.tp_size == 1:
            return full
        if rule.kind in ("column", "vocab"):           # split out features (dim 0)
            return torch.chunk(full, self.tp_size, dim=0)[tp_rank].contiguous()
        if rule.kind == "row":                          # split in features (dim 1)
            return torch.chunk(full, self.tp_size, dim=1)[tp_rank].contiguous()
        raise AssertionError(rule.kind)

    def slice_in_features(self, name: str, vec: torch.Tensor, tp_rank: int) -> torch.Tensor:
        """Shard a per-input-feature vector to match ``slice_for_rank``: split only for row-parallel weights."""
        if self._rule_for(name).kind == "row" and self.tp_size > 1:
            return torch.chunk(vec, self.tp_size, dim=0)[tp_rank].contiguous()
        return vec

    def _rule_for(self, name: str) -> ShardRule:
        for key, rule in self.rules.items():
            if key in name:
                return rule
        return ShardRule("replicate")


def build_qwen3_plan(config, tp_size: int) -> ShardPlan:
    n_q = config.num_attention_heads
    n_kv = config.num_key_value_heads
    assert n_q % tp_size == 0 and n_kv % tp_size == 0, (
        f"TP divisibility: n_q={n_q}, n_kv={n_kv} not both divisible by tp={tp_size} "
        "(tp>n_kv replicate is unsupported)")
    rules = {
        "embed_tokens": ShardRule("vocab"),
        "lm_head": ShardRule("vocab"),
        "q_proj": ShardRule("column"),
        "k_proj": ShardRule("column"),
        "v_proj": ShardRule("column"),
        "o_proj": ShardRule("row"),
        "gate_proj": ShardRule("column"),
        "up_proj": ShardRule("column"),
        "down_proj": ShardRule("row"),
        "norm": ShardRule("replicate"),
    }
    return ShardPlan(rules=rules, tp_size=tp_size)
