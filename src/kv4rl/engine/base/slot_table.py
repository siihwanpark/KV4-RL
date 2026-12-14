"""Per-slot sequence state of the running batch (the sequence-side sibling of PageTable)."""
from __future__ import annotations

import torch

from .sequence import Sequence


class SlotTable:
    """In-flight sequences in fixed slots; active is contiguous in ``[0, n_active)``."""

    def __init__(self, max_num_seqs: int, device: torch.device):
        self.max_num_seqs = max_num_seqs
        self.device = device
        self.seqs: list[Sequence | None] = [None] * max_num_seqs
        self.last_token = torch.zeros(max_num_seqs, dtype=torch.int64, device=device)
        self.n_active = 0

    def admit(self, new_seqs: list[Sequence], free_slots: list[int]) -> None:
        """Place new_seqs into free_slots; ``last_token`` is seeded later by the prefill step."""
        for seq, slot in zip(new_seqs, free_slots):
            self.seqs[slot] = seq
        self.n_active += len(new_seqs)

    def condense(self, perm: list[int]) -> None:
        """Compact survivors to ``[0, len(perm))``; ``perm[i]`` is the old slot of new slot ``i``.
        PageTable.condense must receive the same perm."""
        k = len(perm)
        idx = torch.tensor(perm, dtype=torch.int64, device=self.device)
        self.last_token[:k] = self.last_token[idx]
        survivors = [self.seqs[p] for p in perm]
        for i in range(k):
            self.seqs[i] = survivors[i]
        for i in range(k, self.max_num_seqs):
            self.seqs[i] = None
        self.n_active = k

    def advance_decode(self) -> list[Sequence]:
        """Advance every active slot by one token without a device sync.
        Returns the sequences that hit their generation or sequence-length cap."""
        budget_finished: list[Sequence] = []
        for i in range(self.n_active):
            seq = self.seqs[i]
            seq.num_generated_tokens += 1
            seq.cur_pos = seq.orig_prompt_len + seq.num_generated_tokens - 1
            if (seq.num_generated_tokens >= seq.max_gen_len
                    or seq.orig_prompt_len + seq.num_generated_tokens >= seq.max_seq_len):
                budget_finished.append(seq)
        return budget_finished
