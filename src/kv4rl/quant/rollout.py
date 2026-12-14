"""Rollout quantization specs, their launch-string parsers, and shared grid helpers."""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from torch import Tensor

E4M3_MAX = 448.0


@dataclass(frozen=True)
class KVQuantSpec:
    """Per-(token, head, group) asymmetric INT-b KV grid with fp16 (scale, min); K is rotated post-RoPE."""
    bits: int = 4
    group: int = 128
    rotate_k: bool = True
    # Eight bits is either an integer grid (integer tensor-core decode) or e4m3 (read back as bf16);
    # widths below eight are integer only.
    integer: bool = True
    # Key ``p`` is on the grid iff ``sink <= p < end - window``, ``end`` the length after the step's
    # write; the band outside it is stored apart. Both zero is the all-quantized rung.
    sink: int = 0
    window: int = 0

    @property
    def banded(self) -> bool:
        """Whether the rung keeps a band (``-sidei8``): per-(token, kv head) symmetric int8 rows encoded
        from the exact value, independently of the int4 codes."""
        return self.sink + self.window > 0


DEFAULT_ROT_BLOCK = 256


@dataclass(frozen=True)
class ActQuantSpec:
    # fp8 (per-row e4m3) | fp8-blk (e4m3 per 128-wide group) | int8-rot (per-row INT8 on the
    # block-Hadamard basis)
    fmt: str = "fp8"
    # Hadamard block width of int8-rot, spelled ``-b<width>``; must tile the TP shard.
    block: int = DEFAULT_ROT_BLOCK


@dataclass(frozen=True)
class WeightQuantSpec:
    # int4-g128 (sym RTN) | int4-g128-awq (asym RTN on W·s) | int4-g128-fp8s (e4m3 group scale) | fp8
    # (per-output-channel e4m3) | fp8-blk (128x128 blocks) | int8-rot (per-channel INT8 on Hadamard basis)
    fmt: str = "int4-g128"
    scales: dict[str, Tensor] | None = None     # awq only: {weight_name: fp32 [in] input-channel scale}
    block: int = DEFAULT_ROT_BLOCK              # int8-rot only; see ``ActQuantSpec.block``


def parse_kv_quant(s: str | None) -> KVQuantSpec | None:
    if s is None or s == "none":
        return None
    if s == "fp8":
        return KVQuantSpec(bits=8, group=128, rotate_k=False, integer=False)
    parts = s.split("-")                      # int{4,8}-g128-rotk[-s<sink>w<window>-sidei8]
    bits = int(parts[0].removeprefix("int"))
    group = int(parts[1].removeprefix("g"))
    if bits not in (4, 8):
        raise ValueError(f"kv quant: INT bits must be 4 or 8 ('fp8' is the e4m3 rung at the same "
                         f"width), got {bits} from {s!r}")
    if group != 128:
        raise ValueError(f"kv quant: group must be 128, got {group} from {s!r}")
    sink, window = _parse_exact_band(parts[2:], s)
    unknown = [p for p in parts[2:]
               if p not in ("rotk", "sidei8") and not re.fullmatch(r"s\d+w\d+", p)]
    if unknown:
        # A silently dropped suffix would serve a different rung under the requested name.
        raise ValueError(f"kv quant: unrecognized suffix {unknown} in {s!r}; a rung's suffixes are "
                         f"'-rotk', '-s<sink>w<window>' and '-sidei8'")
    if "rotk" not in parts[2:]:
        raise ValueError(f"kv quant: an integer rung rotates K and is spelled with '-rotk', got {s!r}")
    banded = bool(sink or window)
    if banded != ("sidei8" in parts[2:]):
        raise ValueError(f"kv quant: a band '-s<sink>w<window>' and its int8 storage '-sidei8' go "
                         f"together, got {s!r}")
    if banded and bits != 4:
        raise ValueError(f"kv quant: a band is served on 4-bit codes only, got {s!r}")
    return KVQuantSpec(bits=bits, group=group, rotate_k=True, integer=True, sink=sink, window=window)


def _parse_exact_band(parts: list[str], text: str) -> tuple[int, int]:
    """``(sink, window)`` from an optional ``-s<sink>w<window>`` token; a malformed one is refused
    rather than skipped, since a dropped band would serve the all-quantized rung under its name."""
    bands = []
    for part in parts:
        if not re.match(r"s\d", part):
            continue
        found = re.fullmatch(r"s(\d+)w(\d+)", part)
        if found is None:
            raise ValueError(f"kv quant: a band is '-s<sink>w<window>', got {part!r} in {text!r}")
        bands.append((int(found.group(1)), int(found.group(2))))
    if len(bands) > 1:
        raise ValueError(f"kv quant: one band per rung, got {len(bands)} in {text!r}")
    return bands[0] if bands else (0, 0)


def kv_rung_name(spec: KVQuantSpec | None) -> str:
    """Inverse of ``parse_kv_quant``, for log lines."""
    if spec is None:
        return "none"
    if spec.bits == 8 and not spec.integer:
        return "fp8"
    suffix = "-rotk" if spec.rotate_k else ""
    if spec.banded:
        suffix += f"-s{spec.sink}w{spec.window}-sidei8"
    return f"int{spec.bits}-g{spec.group}{suffix}"


ACT_FORMATS = ("fp8", "fp8-blk", "int8-rot")
WEIGHT_FORMATS = ("int4-g128", "int4-g128-awq", "int4-g128-fp8s", "fp8", "fp8-blk", "int8-rot")
# Widths accepted as ``int8-rot-b<width>``; bare ``int8-rot`` takes :data:`DEFAULT_ROT_BLOCK`.
ROT_BLOCKS = (256,)
# Blockwise fp8 grid: one e4m3 scale per this many activation inputs and per this-squared weight block.
WA_BLOCK = 128


def _split_rot_block(s: str) -> tuple[str, int]:
    """``int8-rot-b256`` -> ``("int8-rot", 256)``; any other format keeps the default width."""
    fmt, sep, suffix = s.rpartition("-b")
    if not sep or not suffix.isdigit():        # 'fp8-blk' is a format, not a width suffix
        return s, DEFAULT_ROT_BLOCK
    if fmt != "int8-rot" or int(suffix) not in ROT_BLOCKS:
        raise ValueError(f"quant: the '-b<width>' suffix belongs to 'int8-rot' at a width in "
                         f"{ROT_BLOCKS}, got {s!r}")
    return fmt, int(suffix)


def parse_act_quant(s: str | None) -> ActQuantSpec | None:
    if s is None or s == "none":
        return None
    fmt, block = _split_rot_block(s)
    if fmt not in ACT_FORMATS:
        raise ValueError(f"act quant: {' | '.join(repr(f) for f in ACT_FORMATS)}, got {s!r}")
    return ActQuantSpec(fmt, block)


def parse_weight_quant(s: str | None, scales_path: str | None = None) -> WeightQuantSpec | None:
    if s is None or s == "none":
        return None
    fmt, block = _split_rot_block(s)
    if fmt not in WEIGHT_FORMATS:
        raise ValueError(f"weight quant: {' | '.join(repr(f) for f in WEIGHT_FORMATS)}, got {s!r}")
    s = fmt
    if (s == "int4-g128-awq") != bool(scales_path):
        raise ValueError(f"weight quant {s!r}: the awq format needs a scales file and no other format "
                         f"takes one (got scales_path={scales_path!r})")
    if not scales_path:
        return WeightQuantSpec(s, None, block)
    scales = torch.load(scales_path, map_location="cpu")["scales"]
    return WeightQuantSpec(s, scales, block)


def check_rung_pairing(act: ActQuantSpec | None, weight: WeightQuantSpec | None) -> None:
    """Refuse an activation rung its weight rung's GEMM does not take, before anything is loaded."""
    if weight is None:
        if act is not None:
            raise ValueError(f"act quant {act.fmt!r} needs a weight rung: an activation rung is "
                             "quantized inside its weight rung's GEMM")
        return
    if weight.fmt == "fp8-blk" and (act is None or act.fmt != "fp8-blk"):
        raise ValueError(
            "weight quant 'fp8-blk' needs act quant 'fp8-blk': the blockwise GEMM takes its "
            "activation on the 1x128 grid, and a row-wise scale would rescale each 128-group by "
            f"another group's absmax (got {act!r})")
    if weight.fmt in ("fp8", "int4-g128-fp8s") and (act is None or act.fmt != "fp8"):
        raise ValueError(
            f"weight quant {weight.fmt!r} needs act quant 'fp8': the GEMM takes its activation on "
            f"the row-wise e4m3 grid (got {act!r})")
    if weight.fmt == "int8-rot" and (act is None or act.fmt != "int8-rot" or act.block != weight.block):
        raise ValueError(
            "weight quant 'int8-rot' needs act quant 'int8-rot' at the same rotation width "
            f"(weight is b{weight.block}): two widths would put the two operands in different bases "
            f"(got {act!r})")
    if weight.fmt in ("int4-g128", "int4-g128-awq") and act is not None:
        raise ValueError(
            f"weight quant {weight.fmt!r} takes no act quant (got {act!r}): the grouped-code GEMM "
            "reads a bf16 activation, so the pair would serve A16 under an A8 label. "
            "'int4-g128-fp8s' is the int4 rung that takes A8")


def in_scale_for(scales: dict[str, Tensor], name: str) -> Tensor:
    """The awq input-channel scale for one projection; a missing name raises rather than mixing grids."""
    if name not in scales:
        raise ValueError(f"awq scales do not name {name!r}: the file has to carry every projection "
                         "the engine quantizes, since the alternative is a mix of two grids")
    return scales[name]


def to_e4m3(x: Tensor) -> Tensor:
    """Saturating cast to e4m3: ``Tensor.to`` maps out-of-range values to NaN, which would poison the
    paged pool."""
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)


def fp8_group_scales(scales: Tensor) -> tuple[Tensor, Tensor]:
    """Split INT4 group scales ``[out, groups]`` into an e4m3 group scale and its fp32 channel scale.
    The group scale is divided by eight, the INT4 code magnitude, so ``code * group`` stays in e4m3 range."""
    s = scales.float()
    chan = s.abs().amax(-1, keepdim=True).clamp_min(1e-12) / E4M3_MAX
    group = ((s / chan).to(torch.float8_e4m3fn).float() / 8.0).to(torch.float8_e4m3fn)
    return group, (chan * 8.0).squeeze(-1)
