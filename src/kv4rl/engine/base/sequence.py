"""Per-sequence state for continuous batching."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from enum import Enum, auto

from torch import Tensor


class Status(Enum):
    PENDING = auto()
    PREFILL = auto()
    DECODE = auto()
    COMPLETE = auto()
    # Terminal: stop_condition ended the request early; content holds a valid prompt + generated prefix.
    PARTIAL = auto()


@dataclass
class Sequence:
    """One request's state: ``PENDING → PREFILL → DECODE → COMPLETE | PARTIAL``.
    ``prompt_len`` grows on recompute preemption; ``orig_prompt_len`` stays the response boundary."""

    seq_id: int

    # Halts at min(max_seq_len, max_gen_len).
    max_seq_len: int
    max_gen_len: int

    prompt_ids: Tensor
    prompt_len: int
    # Engine-pooled rows with sentinels and prompt already written; InitVar keeps no second reference.
    content_buf: InitVar[Tensor]
    logprob_buf: InitVar[Tensor]
    orig_prompt_len: int = field(init=False)
    content: Tensor = field(init=False)
    # Behavior logprob per sampled token at the same index as ``content``; NaN until written, and
    # only filled under ``SamplingParams.return_logprobs``.
    token_logprobs: Tensor = field(init=False)

    status: Status = field(default=Status.PENDING)
    num_prefilled_tokens: int = field(default=0)
    num_generated_tokens: int = field(default=0)

    cur_pos: int = field(default=0)

    def __post_init__(self, content_buf, logprob_buf):
        self.orig_prompt_len = self.prompt_len
        self.content = content_buf
        self.token_logprobs = logprob_buf

    def reset_for_recompute(self) -> None:
        """Re-prefill ``prompt + generated`` after preemption; ``num_generated_tokens`` is kept so
        generation resumes at the next token index."""
        self.prompt_len = self.orig_prompt_len + self.num_generated_tokens
        self.num_prefilled_tokens = 0
        self.cur_pos = 0
        self.status = Status.PREFILL
