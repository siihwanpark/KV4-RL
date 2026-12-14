"""Per-token logprobs for the FSDP-wrapped HF actor via varlen packing and fused linear cross-entropy."""

from __future__ import annotations

import types

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from kv4rl.rlvr.triton import linear_cross_entropy


class _AllReduceMeanGrad(torch.autograd.Function):
    """Identity forward; backward MEAN-all-reduces the grad. The fused-CE lm_head matmul runs
    outside the FSDP forward, so FSDP's gradient averaging never covers it."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            g = g.clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g /= dist.get_world_size()
        return g


class ActorForward:
    """Logprobs from a pad-free varlen-packed forward, returned as ``[N, max_R]`` FP32 with padding zeroed.
    The forward always goes through the FSDP wrapper's ``__call__`` so the root pre-forward hooks fire."""

    def __init__(self, hf_model, temperature: float = 1.0):
        self.hf_model = hf_model
        self.device = next(hf_model.parameters()).device
        self.temperature = float(temperature)   # applied inside the fused kernel
        _bind_hidden_forward(hf_model)

    def build_response_mask(self, response_lengths: Tensor, max_R: int) -> Tensor:
        """``[N, max_R]`` response mask without a forward, for when ``logp_old`` is not needed."""
        n = len(response_lengths)
        mask = torch.zeros(n, max_R, dtype=torch.float32, device=self.device)
        for i in range(n):
            r = int(response_lengths[i])
            if r > 0:
                mask[i, :r] = 1.0
        return mask

    def forward_logprobs(
        self,
        prompt_ids_list: list[Tensor],
        response_ids_list: list[Tensor],
        response_lengths: Tensor,
        max_R: int,
        max_token_len: int,
        force_num_micro: int,
    ) -> tuple[Tensor, Tensor]:
        """No-grad logprobs over token-budget chunks; returns ``(logp, response_mask)``. Each chunk
        all-gathers lm_head, so ``force_num_micro`` must be the DP-synced count or NCCL hangs."""
        N = len(prompt_ids_list)
        if N == 0:
            empty = torch.zeros(0, max_R, dtype=torch.float32, device=self.device)
            return empty, empty.clone()

        chunks = self._plan_logp_chunks(
            prompt_ids_list, response_lengths, max_token_len, force_num_micro=force_num_micro,
        )

        out_logp = torch.zeros(N, max_R, dtype=torch.float32, device=self.device)
        out_mask = torch.zeros(N, max_R, dtype=torch.float32, device=self.device)
        # no_grad, not inference_mode: the lm_head ``full_tensor()`` gather is autograd-aware and
        # inference_mode forbids its ``detach_`` on the DTensor.
        with torch.no_grad():
            for idx in chunks:
                logp_chunk, mask_chunk = self._forward_chunk(
                    [prompt_ids_list[i] for i in idx],
                    [response_ids_list[i] for i in idx],
                    response_lengths[idx],
                    max_R=max_R,
                )
                out_logp[idx] = logp_chunk
                out_mask[idx] = mask_chunk

        return out_logp, out_mask

    @staticmethod
    def _plan_logp_chunks(
        prompt_ids_list, response_lengths, max_token_len, force_num_micro: int | None = None,
    ) -> list[list[int]]:
        from kv4rl.rlvr.core.micro_batch import plan_token_micro_batches

        seqlens = [
            int(prompt_ids_list[i].numel()) + int(response_lengths[i])
            for i in range(len(prompt_ids_list))
        ]
        return plan_token_micro_batches(seqlens, max_token_len, force_num_micro=force_num_micro)

    def forward_logprobs_grad(
        self,
        prompt_ids_list: list[Tensor],
        response_ids_list: list[Tensor],
        response_lengths: Tensor,
        max_R: int,
        return_entropy: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """Grad-enabled logprobs for one micro-batch, optionally with per-token entropy."""
        return self._forward_chunk(
            prompt_ids_list, response_ids_list, response_lengths,
            max_R=max_R, return_entropy=return_entropy,
        )

    def _forward_chunk(
        self,
        prompt_ids_list: list[Tensor],
        response_ids_list: list[Tensor],
        response_lengths: Tensor,
        max_R: int,
        return_entropy: bool = False,
    ):
        """Pack rows into one ``(1, total_nnz)`` sequence with per-row position_ids resets, from which FA2
        infers sequence boundaries (``attention_mask=None``); outputs scatter back to ``[N, max_R]``."""
        N = len(prompt_ids_list)
        dev = self.device
        if N == 0:
            empty = torch.zeros(0, max_R, dtype=torch.float32, device=dev)
            if return_entropy:
                return empty, empty.clone(), empty.clone()
            return empty, empty.clone()

        response_mask = torch.zeros(N, max_R, dtype=torch.float32, device=dev)
        input_chunks: list[Tensor] = []
        posid_chunks: list[Tensor] = []
        gather_idx: list[Tensor] = []   # packed positions whose hidden predicts a resp token
        rows: list[Tensor] = []
        cols: list[Tensor] = []
        targets: list[Tensor] = []
        offset = 0
        for i in range(N):
            p = prompt_ids_list[i].to(dev, dtype=torch.long)
            p_len = int(p.numel())
            r_len = int(response_lengths[i])
            r = response_ids_list[i][:r_len].to(dev, dtype=torch.long)
            seq = torch.cat([p, r]) if r_len > 0 else p
            input_chunks.append(seq)
            posids = torch.arange(p_len + r_len, device=dev)
            posid_chunks.append(posids)
            if r_len > 0:
                # The last prompt token through the second-to-last response token predict
                # response tokens 0..r_len-1.
                start = offset + p_len - 1
                gather_idx.append(torch.arange(start, start + r_len, device=dev))
                rows.append(torch.full((r_len,), i, device=dev, dtype=torch.long))
                cols.append(torch.arange(r_len, device=dev))
                targets.append(r)
                response_mask[i, :r_len] = 1.0
            offset += p_len + r_len

        input_ids = torch.cat(input_chunks).unsqueeze(0)        # [1, total_nnz]
        position_ids = torch.cat(posid_chunks).unsqueeze(0)     # [1, total_nnz]

        hidden = self.hf_model(
            input_ids=input_ids,
            attention_mask=None,
            position_ids=position_ids,
        )
        hidden_packed = hidden[0]                              # [total_nnz, H]

        if not gather_idx:   # every response empty
            zeros = torch.zeros(N, max_R, dtype=torch.float32, device=dev)
            if return_entropy:
                return zeros, response_mask, zeros.clone()
            return zeros, response_mask

        resp_hidden = hidden_packed[torch.cat(gather_idx)].unsqueeze(0)   # [1, total_resp, H]
        target_ids = torch.cat(targets).unsqueeze(0)                      # [1, total_resp]
        lm_weight = self._lm_head_weight(resp_hidden.dtype)
        logp_flat, ent_flat = self._logp_entropy(
            resp_hidden, lm_weight, target_ids, return_entropy,
        )
        rows_t, cols_t = torch.cat(rows), torch.cat(cols)
        out_logp = torch.zeros(N, max_R, dtype=torch.float32, device=dev).index_put(
            (rows_t, cols_t), logp_flat.squeeze(0),
        )
        if return_entropy:
            out_ent = torch.zeros(N, max_R, dtype=torch.float32, device=dev).index_put(
                (rows_t, cols_t), ent_flat.squeeze(0),
            )
            return out_logp, response_mask, out_ent
        return out_logp, response_mask

    def _lm_head_weight(self, dtype: torch.dtype) -> Tensor:
        """Full contiguous lm_head weight in ``dtype``; a DTensor is all-gathered and gets the cross-rank grad mean."""
        inner = self.hf_model.module if hasattr(self.hf_model, "module") else self.hf_model
        w = inner.lm_head.weight
        if isinstance(w, DTensor):
            w = _AllReduceMeanGrad.apply(w.full_tensor())
        return w.to(dtype).contiguous()

    def _logp_entropy(
        self, hidden: Tensor, lm_weight: Tensor, target_ids: Tensor, return_entropy: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """logp (and entropy) at response positions via fused ``linear_cross_entropy``; logits never materialize."""
        # The kernel applies the temperature; do not divide again.
        logp, ent = linear_cross_entropy(
            hidden.contiguous(), lm_weight, target_ids.contiguous(), self.temperature, "none",
        )
        logp = logp.view(target_ids.shape).float()
        ent = ent.view(target_ids.shape).float() if return_entropy else None
        return logp, ent


# Marks the rebind so it is idempotent across ActorForward instances sharing one wrapper.
_HIDDEN_FORWARD = "_actor_hidden_forward"


def _bind_hidden_forward(wrapper) -> None:
    """Rebind the inner model's ``forward`` to return the last hidden state (no lm_head, no logits).
    ``fully_shard`` is in-place, so the inner model is the wrapper itself."""
    inner = wrapper.module if hasattr(wrapper, "module") else wrapper
    if getattr(inner, _HIDDEN_FORWARD, False):
        return

    def _hidden_forward(m, input_ids=None, attention_mask=None, position_ids=None, **kw):
        # The root pre-forward hook does not gather root-owned params (e.g. ``norm``) on a mesh sliced
        # from a 2D mesh; ``unshard()`` is idempotent and the root stays unsharded after forward.
        if isinstance(m, FSDPModule):
            m.unshard()
        body = m.model(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, use_cache=False,
        )
        return body.last_hidden_state

    inner.forward = types.MethodType(_hidden_forward, inner)
    setattr(inner, _HIDDEN_FORWARD, True)
