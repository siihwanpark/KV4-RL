"""AWQ input-channel scales for the W4A16 rollout rung, searched once per fused group."""
from __future__ import annotations

import argparse
import time
from typing import Iterable

import torch
from torch import Tensor, nn

from kv4rl.quant.schemes import rtn_quantize_weight

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FUSED_GROUPS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))


@torch.no_grad()
def collect_linear_inputs(model: nn.Module, tokenizer, texts: Iterable[str], seq_len: int = 2048,
                          rows_per_linear: int = 4096, seed: int = 0) -> dict[str, Tensor]:
    """``{weight_name: X}`` with ``X`` a random ``[rows, in]`` subset of each projection's inputs.
    The row budget is spread evenly over the texts so the first documents cannot fill it alone."""
    device = next(model.parameters()).device
    texts = list(texts)
    per_text = -(-rows_per_linear // max(1, len(texts)))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    buffers: dict[str, list[Tensor]] = {}
    counts: dict[str, int] = {}
    hooks = []

    def make_hook(name: str):
        def hook(_mod, inputs, _out):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            room = min(per_text, rows_per_linear - counts.get(name, 0))
            if room <= 0:
                return
            take = min(room, x.shape[0])
            idx = torch.randperm(x.shape[0], generator=gen)[:take].to(x.device)
            buffers.setdefault(name, []).append(x.index_select(0, idx).to(torch.bfloat16))
            counts[name] = counts.get(name, 0) + take
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(p) for p in PROJECTIONS):
            hooks.append(mod.register_forward_hook(make_hook(name + ".weight")))
    try:
        for text in texts:
            ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len).input_ids
            model(ids.to(device))
    finally:
        for h in hooks:
            h.remove()
    return {name: torch.cat(chunks, 0) for name, chunks in buffers.items()}


@torch.no_grad()
def search_scales(weights: list[Tensor], x: Tensor, n_grid: int = 20) -> Tensor:
    """fp32 ``[in]`` scale ``s = mean|x|^alpha`` shared by ``weights``, alpha minimizing the summed
    output error ``sum_w || x (Q(W s)/s - W)^T ||^2`` (summed so members weigh as in the fused GEMM)."""
    xf = x.float()
    act = xf.abs().mean(0).clamp_min(1e-5)
    refs = [xf @ w.float().T for w in weights]
    best_s, best_loss = torch.ones_like(act), float("inf")
    for i in range(n_grid):
        alpha = i / (n_grid - 1)
        s = act.pow(alpha)
        s = s / (s.max() * s.min()).sqrt()
        loss = 0.0
        for w, ref in zip(weights, refs):
            wq = _awq_round_trip(w, s).float()
            loss += float((xf @ wq.T - ref).pow(2).sum(dtype=torch.float64))
        if loss < best_loss:
            best_s, best_loss = s, loss
    return best_s


def _awq_round_trip(w: Tensor, s: Tensor) -> Tensor:
    out, inp = w.shape
    ng = inp // 128
    s = s.to(w.device, torch.float32)
    q, scales, zp = rtn_quantize_weight(w.float() * s, bits=4, group_size=128, symmetric=False)
    wq = (q.view(out, ng, 128).float() - zp.view(out, ng, 1).float()) * scales.view(out, ng, 1).float()
    return (wq.view(out, inp) / s).to(w.dtype)


def search_all(weights: dict[str, Tensor], inputs: dict[str, Tensor],
               n_grid: int = 20) -> dict[str, Tensor]:
    """One ``alpha`` per fused group, since the engine folds ``1/s`` into the activation it shares.
    Group members share one tensor object, so their scales are exactly equal."""
    scales: dict[str, Tensor] = {}
    for names in _search_units(inputs):
        # q/k/v read one activation, as do gate/up, so any member's collected rows are the group's.
        s = search_scales([weights[n] for n in names], inputs[names[0]], n_grid)
        s = s.cpu()
        for name in names:
            scales[name] = s
    return scales


def _search_units(inputs: dict[str, Tensor]) -> list[list[str]]:
    """``inputs``'s names partitioned into the units one alpha is searched over: every
    :data:`FUSED_GROUPS` instance first, then whatever is left one at a time."""
    units: list[list[str]] = []
    grouped: set[str] = set()
    for members in FUSED_GROUPS:
        head = members[0] + ".weight"
        for name in sorted(n for n in inputs if n.endswith(head)):
            group = [name[: -len(head)] + m + ".weight" for m in members]
            missing = [n for n in group if n not in inputs]
            if missing:
                raise ValueError(f"fused group {group} is incomplete: {missing} saw no calibration "
                                 "input, so the vector their shared GEMM folds would be searched "
                                 "against part of the group")
            units.append(group)
            grouped.update(group)
    units.extend([n] for n in inputs if n not in grouped)
    return units


def calibration_texts(n_samples: int) -> list[str]:
    """The first ``n_samples`` C4 documents, streamed."""
    from datasets import load_dataset
    stream = load_dataset("allenai/c4", "en", split="train", streaming=True)
    return [row["text"] for row in stream.take(n_samples)]


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description="AWQ input-channel scales for the int4-g128-awq rollout rung")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--out", required=True,
                    help="torch.save target: {'scales': {weight_name: fp32 [in] scale}}")
    ap.add_argument("--n-samples", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--rows-per-linear", type=int, default=4096)
    ap.add_argument("--n-grid", type=int, default=20)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    texts = calibration_texts(a.n_samples)
    t0 = time.perf_counter()
    inputs = collect_linear_inputs(model, tok, texts, a.seq_len, a.rows_per_linear)
    t_collect = time.perf_counter() - t0
    weights = {n: p.detach() for n, p in model.named_parameters() if n in inputs}
    t0 = time.perf_counter()
    scales = search_all(weights, inputs, a.n_grid)
    t_search = time.perf_counter() - t0
    torch.save({"scales": scales}, a.out)
    print(f"saved {len(scales)} scales -> {a.out} "
          f"(collect {t_collect:.0f}s, search {t_search:.0f}s)")


if __name__ == "__main__":
    main()
