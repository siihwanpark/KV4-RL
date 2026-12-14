# KV4-RL

Official implementation of [**KV4-RL: Unlocking Faster Asynchronous Rollouts for RLVR with INT4 KV Cache Quantization**](https://arxiv.org/abs/2610.14448).

GRPO training with quantized rollout (KV cache, weights, and activations) served by a built-in inference engine.
The trainer keeps the policy in bf16 under FSDP2 and runs a colocated tensor-parallel rollout engine that quantizes the KV cache and/or linear layers down to 4 bits.
It supports partial rollouts with bounded staleness, truncated importance sampling (TIS), multi-seed experiment grids, and statistical arm comparison on math reasoning benchmarks for Qwen3 base models.

## Contents

- [Setup](#setup)
- [Usage](#usage)
- [Datasets and evaluation](#datasets-and-evaluation)
- [Quantization rungs](#quantization-rungs)
- [Default GRPO configuration](#default-grpo-configuration)
- [GPU architecture compatibility](#gpu-architecture-compatibility)
- [Repository layout](#repository-layout)
- [Third-party code](#third-party-code)
- [Citation](#citation)
- [License](#license)

## Setup

Requirements: Linux x86-64, NVIDIA GPUs with a driver supporting CUDA 12.8 (R570 or newer), and `git`, `curl`, `tar`, `xz`, and `g++`.
Every rung runs on Hopper; [GPU architecture compatibility](#gpu-architecture-compatibility) lists what runs on Blackwell and Ampere.
`scripts/setup_env.sh` builds the rest and is idempotent, so rerunning it resumes after a failed step.

```bash
bash scripts/setup_env.sh   # once
source scripts/env.sh       # in every new shell, before running scripts
```

The script requires no root and changes nothing system-wide.
Outside the repo it writes only uv's own files: `uv` in `~/.local/bin` if missing, the Python 3.12 that uv manages, and uv's download cache in `~/.cache/uv` (about 11 GB, which `uv cache clean` frees).
Inside the repo it populates two gitignored directories, about 13 GB in total:

| Path | Contents | Why it is needed |
|---|---|---|
| `.venv/` | Python 3.12 with `requirements.txt`: torch 2.10.0 (CUDA 12.8), vLLM 0.18.0, flashinfer 0.6.6, flash-attn-3 3.0.0, flash-attn 2.8.1 | runtime environment |
| `third_party/cuda/` | CUDA 12.8.1 compiler (`nvcc`) and headers | kernels are JIT-compiled on first use, and pip's CUDA 12 wheels do not include `nvcc` |
| `third_party/DeepGEMM/` | DeepGEMM 2.6.1, built from source | GEMM backend for the `fp8-blk` rung |
| `third_party/cutlass/`, `third_party/vllm/` | CUTLASS v4.2.1 and vLLM v0.18.0 source trees | C++ headers read when the engine compiles its own GEMM kernels |

`scripts/env.sh` prepends `.venv/bin` and `third_party/cuda/bin` to `PATH` and sets `CUDA_HOME` to `third_party/cuda`.
To compile against other CUTLASS or vLLM checkouts, set `KV4RL_CUTLASS_DIR` and `KV4RL_VLLM_CSRC_DIR`.
The shell scripts set `PYTHONPATH=src` automatically; if you prefer running `python -m kv4rl...` directly without `PYTHONPATH=src`, you can install the package in editable mode after setup:

```bash
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
```

## Usage

### Single run

```bash
# bf16 rollout (default: Qwen/Qwen3-4B-Base on GPUs 0,1,2,3)
bash scripts/grpo.sh 0,1,2,3

# INT4 KV cache rollout with an INT8 sink/window band
ENGINE_KV_QUANT=int4-g128-rotk-s16w128-sidei8 bash scripts/grpo.sh 0,1,2,3

# INT8 W8A8 rollout
ENGINE_WEIGHT_QUANT=int8-rot ENGINE_ACT_QUANT=int8-rot bash scripts/grpo.sh 0,1,2,3

# Custom model and schedule
MODEL_NAME=Qwen/Qwen3-8B-Base NUM_ITERATIONS=300 EVAL_STEPS=50 bash scripts/grpo.sh 0,1,2,3
```

Run `bash scripts/grpo.sh --help` for all environment variables and defaults.
The first run downloads the model and datasets from the Hugging Face Hub; subsequent runs read from the local cache.

### AWQ scales (`int4-g128-awq`)

The `int4-g128-awq` rung requires a precomputed scales file passed via `ENGINE_WEIGHT_QUANT_SCALES`:

```bash
PYTHONPATH=src python -m kv4rl.quant.awq --model Qwen/Qwen3-8B-Base --out scales.pt
ENGINE_WEIGHT_QUANT=int4-g128-awq ENGINE_WEIGHT_QUANT_SCALES=scales.pt bash scripts/grpo.sh 0,1,2,3
```

### Multi-seed experiment grid

`scripts/run_exp.sh` runs a grid of GRPO runs over `MODELS` (`8b` by default, also `4b`), `QUANTS` (`bf16 kv4`, also `kv8i`, `bandi8`), and `SEEDS` (`42 43 44`) using 400 updates (10 warmup) and `KL_COEF=0`.
Multiple launchers (one per 4 GPUs) share the grid via per-cell locks, and relaunching resumes unfinished cells from their latest complete checkpoint.

```bash
bash scripts/run_exp.sh 0,1,2,3                                       # single 4-GPU launcher
bash scripts/run_exp.sh 0,1,2,3 & bash scripts/run_exp.sh 4,5,6,7 &   # two launchers on an 8-GPU node
MODELS=4b QUANTS="bf16 kv4" SEEDS="42 43" bash scripts/run_exp.sh     # custom subset
DRY_RUN=1 bash scripts/run_exp.sh                                     # preview grid state
```

Set `WANDB_API_KEY` in the environment to log runs to Weights & Biases; leave it unset to log locally only.

### Comparing arms

`kv4rl.rlvr.compare` compares two arms of a `run_exp.sh` grid using their `eval_problems.jsonl` files, reporting per-checkpoint evaluation error, same-seed paired differences by problem, and a Welch's *t* confidence interval over seeds with a non-inferiority verdict at `--margin` (in percentage points):

```bash
PYTHONPATH=src python -m kv4rl.rlvr.compare outputs/exp --baseline bf16 --variant kv4 --margin 2
```

### Outputs and logging

Each run writes:
- `OUTPUT_DIR/train_metrics.jsonl` — per-iteration training metrics
- `OUTPUT_DIR/eval_metrics.jsonl` — evaluation summaries
- `OUTPUT_DIR/eval_problems.jsonl` — per-problem summed scores over *k* samples

Resuming from a checkpoint truncates rows written past that checkpoint before continuing.
Setting `REPORT_TO=wandb` also logs training and evaluation metrics to Weights & Biases using standard `WANDB_*` environment variables (`WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_NAME`, `WANDB_RUN_GROUP`, `WANDB_TAGS`).

## Datasets and evaluation

Training uses raw prompts (no chat template) with the `Let's think step by step and output the final answer within \boxed{}.` instruction and `math-verify` grading.
Evaluation runs in an isolated bf16 engine by default (`EVAL_FORCE_BF16=1`).

| Role | Dataset | Split | Default samples (*k*) |
|---|---|---|---|
| Training | `open-r1/DAPO-Math-17k-Processed` (`en`) | `train` | `NUM_GENERATIONS=8` |
| Periodic eval (`EVAL_TASKS`) | `HuggingFaceH4/MATH-500` (`math`) | `test` | 8 |
| Periodic eval (`EVAL_TASKS`) | `Maxwell-Jia/AIME_2024` (`aime24`) | `train` | 32 |
| Periodic eval (`EVAL_TASKS`) | `yentinglin/aime_2025` (`aime25`) | `train` | 32 |
| Final eval (`EVAL_FINAL_TASKS`) | `math-ai/amc23` (`amc23`) | `test` | 32 |
| Final eval (`EVAL_FINAL_TASKS`) | `math-ai/olympiadbench` (`olympiadbench`) | `test` | 8 |
| Final eval (`EVAL_FINAL_TASKS`) | `math-ai/minervamath` (`minervamath`) | `test` | 8 |

## Quantization rungs

A *rung* is one quantization setting of the rollout engine, a step on the ladder from bf16 down to 4 bits.
Only the engine that generates rollouts is quantized.
The policy being trained is never quantized, and evaluation also runs in bf16 (`EVAL_FORCE_BF16=1`).
Three variables pick the rung, and `none`, the default for all three, is the bf16 baseline.

`ENGINE_KV_QUANT` sets how the KV cache is stored:

| `ENGINE_KV_QUANT` | KV cache |
|---|---|
| `none` | bf16 |
| `fp8` | e4m3 |
| `int8-g128-rotk` | INT8 with a scale and a minimum per group of 128 values, keys rotated before quantization |
| `int4-g128-rotk` | the same at INT4 |
| `int4-g128-rotk-s16w128-sidei8` | INT4, except that the first 16 tokens and the latest 128 tokens are read from INT8 copies kept in a separate pool |

`ENGINE_WEIGHT_QUANT` and `ENGINE_ACT_QUANT` set the linear layers, and only the pairs below are accepted:

| `ENGINE_WEIGHT_QUANT` | `ENGINE_ACT_QUANT` | Linear layers |
|---|---|---|
| `int4-g128` | `none` | INT4 weights with a scale per 128 inputs, bf16 activations |
| `int4-g128-awq` | `none` | the same after AWQ rescaling, which needs the scales file above |
| `int4-g128-fp8s` | `fp8` | INT4 weights with e4m3 group scales, e4m3 activations |
| `fp8` | `fp8` | e4m3 weights with a scale per output channel, e4m3 activations with a scale per token |
| `fp8-blk` | `fp8-blk` | e4m3 with a scale per 128×128 weight block and per 128 activation values |
| `int8-rot` | `int8-rot` | INT8 weights and activations in a Hadamard-rotated basis of block width 256 (`int8-rot-b256` names the same rung) |

Naming conventions:
- `int4`, `int8`, `fp8`: numeric format; `g128`: one scale per group of 128 values.
- `rotk`: Hadamard rotation of keys before quantization to spread outlier channels across the group.
- `s16w128-sidei8`: keeps INT8 copies of the first 16 tokens (attention sink) and latest 128 tokens (window) in a side pool while reading the rest of the cache in INT4.

Quantized rungs JIT-compile some CUDA kernels on first use (taking a few minutes) and cache builds in `~/.cache/kv4rl` (`KV4RL_CACHE_DIR`).

## Default GRPO configuration

The defaults of `scripts/grpo.sh` follow what RL training from a base model has largely settled on since [DAPO], and `scripts/run_exp.sh` keeps them.
Where published recipes still disagree, the notes below say which side the default takes and why.
Framework defaults were read on 2026-09-30 from [verl][verl-actor] (and its [DAPO recipe][verl-dapo]), [TRL][trl-config], [slime][slime-args] and [SkyRL][skyrl-dapo].

| Setting | Default |
|---|---|
| KL term | none (`KL_COEF=0`), so no reference model is loaded |
| Loss | mean over every response token of the mini-batch |
| Advantage | reward minus the group mean, divided by the group standard deviation |
| Optimizer steps per rollout | 1 (`PPO_MINI_BATCH_SIZE` equal to `TRAIN_BATCH_SIZE`, `PPO_EPOCHS=1`) |
| Clip range | ε_low 0.2, ε_high 0.28, dual-clip bound 10 |
| Entropy bonus | none |
| Optimizer | AdamW, learning rate 1e-6 held constant after 10 warmup updates, weight decay 0.01, gradient clipping 1.0 |
| Rollout sampling | temperature 1.0, top-p 1.0, no top-k |
| Batch | 128 prompts × 8 responses |
| Response length | 16,384 tokens, and a truncated response is graded as it stands |
| Groups whose responses all get one reward | kept, with zero advantage |
| Off-policy correction | truncated importance sampling (TIS) with cap 5 |

- **Where the field agrees.**
  DAPO drops the KL term because a long reasoning policy is expected to move far from its initial model, and [Skywork-OR1], [AceReason], [Magistral] and [Olmo 3] train without it as well.
  DAPO also averages the loss over all tokens rather than per response, which [Lite PPO] found effective on Qwen3 base models.
  A constant learning rate of 1e-6 and a sampling temperature of 1.0 are shared by DAPO's recipe, [Dr. GRPO], Skywork-OR1 and Olmo 3.
  DAPO's recipe adds no entropy bonus, and Magistral found one unstable across datasets.
  verl and TRL default to all of these: no KL term, a token-mean loss, learning rate 1e-6, no entropy bonus, temperature 1.0 and top-p 1.0.
- **Advantage normalization.**
  Dividing by the group's standard deviation is GRPO's normalization and the default of verl and TRL.
  Dr. GRPO and Olmo 3 drop the division because it up-weights questions that are almost always solved or almost always failed, and Lite PPO divides by the batch's deviation instead.
  [ScaleRL] and Magistral compared these options and found no significant difference, so the default keeps GRPO's.
- **One optimizer step per rollout.**
  DAPO takes 16 optimizer steps per rollout batch, and verl's defaults take 4.
  Skywork-OR1 found that more steps per rollout accelerate entropy collapse and degrade test accuracy, AceReason saw entropy collapse around step 100 with 2 or 4, and Magistral saw accuracy degrade beyond 2.
  All three train with one step per rollout batch, as do TRL's defaults and Olmo 3.
- **Clip range.**
  0.2 and 0.28 are DAPO's clip-higher values, and the dual-clip bound of 10 is its verl recipe's.
  With one optimizer step per rollout the importance ratio stays at 1, so no bound ever binds, and the values matter only once `PPO_MINI_BATCH_SIZE` is set below `TRAIN_BATCH_SIZE`.
  Skywork-OR1 found 0.28 too high at 4 steps per rollout, where 0.25 and 0.265 worked better.
- **Weight decay and warmup.**
  DAPO's recipe uses a weight decay of 0.1 and verl 0.01, but at a learning rate of 1e-6 even 0.1 shrinks the weights by only 6e-5 of their value over 600 updates (learning rate × decay × updates), so the choice hardly matters.
  The 10 warmup updates are those of DAPO's recipe, whose paper states 20.
- **Overlong responses.**
  DAPO softly penalizes responses longer than 16,384 tokens within a 4,096-token buffer.
  [AceReason-Nemotron 1.1] found that masking truncated responses helps at 8K and 16K tokens and hurts at 32K, [JustRL] saw DAPO's length penalty lower AIME 2024 from 55% to 50%, and Olmo 3 found no consistent gain from masking.
  The default leaves both off, as verl and TRL do, and `response_length/clip_ratio` logs the truncated share, so masking can be revisited if that share grows.
- **Groups whose responses all get one reward.**
  Such a group has zero advantage and contributes no gradient.
  DAPO replaces these groups by sampling more prompts, and Skywork-OR1 and Olmo 3 remove them from the batch.
  The default keeps them, as verl and TRL do by default, because refilling multiplies the rollout cost this repository sets out to reduce (SkyRL's DAPO script turns refilling off "since this greatly slows down inference").
  Their tokens still count in the token mean, so a growing share shrinks the gradient, and `critic/advantages/zero_group_solved_frac` and `critic/advantages/zero_group_failed_frac` log the shares of groups that all succeeded and all failed.
- **TIS cap.**
  Partial rollout trains on tokens sampled up to 12 policy versions earlier, and a quantized rollout samples from a perturbed policy, so each token's loss, the KL term included when `KL_COEF` is positive, is weighted by min(π_prox/π_behav, C).
  Olmo 3 and slime cap the weight at 2.
  In our quantized-rollout runs most tokens that a cap of 2 truncated had a negative advantage, so a cap that low mainly softened the penalty on bad responses, and the default uses 5.

[DAPO]: https://arxiv.org/abs/2503.14476
[Dr. GRPO]: https://arxiv.org/abs/2503.20783
[Skywork-OR1]: https://arxiv.org/abs/2505.22312
[AceReason]: https://arxiv.org/abs/2505.16400
[AceReason-Nemotron 1.1]: https://arxiv.org/abs/2506.13284
[Magistral]: https://arxiv.org/abs/2506.10910
[Lite PPO]: https://arxiv.org/abs/2508.08221
[ScaleRL]: https://arxiv.org/abs/2510.13786
[Olmo 3]: https://arxiv.org/abs/2512.13961
[JustRL]: https://arxiv.org/abs/2512.16649
[verl-actor]: https://github.com/volcengine/verl/blob/fbb4b3a8bf636f290c9c59fc346f756849e9c241/verl/trainer/config/actor/actor.yaml
[verl-dapo]: https://github.com/verl-project/verl-recipe/blob/242c73fcadf331e7214c4b48f67423f45239cea8/dapo/run_dapo_qwen2.5_32b.sh
[trl-config]: https://github.com/huggingface/trl/blob/4c623f3d154548209963842c6717e99f51b5a5b2/trl/trainer/grpo_config.py
[slime-args]: https://github.com/THUDM/slime/blob/8088a4b4450ac374e1439cf2310ba3add370997d/slime/utils/arguments.py
[skyrl-dapo]: https://github.com/NovaSky-AI/SkyRL/blob/1f59e633c641c54e615f632ea1fd31d765c13a3c/examples/train/algorithms/dapo/run_dapo_qwen2.5_32b_aime.sh

## GPU architecture compatibility

Hopper (H100, H200) is the target architecture, and the code was developed and run on H200.
Blackwell (B200) and Ampere (A100) have not been run yet.
Their columns below come from the GPU architectures compiled into each installed binary and from building the kernels that compile on first use for sm_100 and sm_80.

| What you run | Hopper (H100, H200) | Blackwell (B200) | Ampere (A100) |
|---|---|---|---|
| Training (actor forward and backward) | ✅ with FA3 | 🟡 with FA2 | 🟡 with FA2 |
| bf16 rollout (all three rung variables `none`) | ✅ | 🟡 | 🟡 |
| `ENGINE_KV_QUANT=fp8` | ✅ | 🟡 | 🟡 |
| `ENGINE_KV_QUANT=int8-g128-rotk`, `int4-g128-rotk`, `int4-g128-rotk-s<sink>w<window>-sidei8` | ✅ | 🟡 | 🟡 |
| `ENGINE_WEIGHT_QUANT=int4-g128`, `int4-g128-awq` | ✅ Marlin and Machete | 🟡 Marlin only | 🟡 Marlin only |
| `fp8-blk` | ✅ | 🟡 on a different GEMM kernel | ❌ |
| `fp8`, `int8-rot`, `int4-g128-fp8s` | ✅ | ❌ | ❌ |

✅ runs. 🟡 is built for this GPU and expected to run, but has not been run on it. ❌ does not run: the engine stops with an error.
Rungs combine, so a run works on a GPU only if every rung it sets works there.

- **`fp8`, `int8-rot` and `int4-g128-fp8s` are Hopper-only.**
  Their GEMMs are the engine's own CUTLASS kernels (`src/kv4rl/engine/native/w8a8`, `w4a8`), built on SM90's TMA warp-specialized WGMMA mainloops and compiled for sm_90a only.
  Blackwell has no WGMMA, since its tensor cores are driven by tcgen05 instead, and Ampere has neither WGMMA nor FP8 tensor cores.
  Running these rungs on Blackwell would need the kernels rewritten on CUTLASS's SM100 collectives, and that port has not been done.
  `int4-g128-fp8s` also reorders its weights with a vLLM kernel that vLLM builds for sm_90a only.
- **Training attention.**
  FA3 ships Hopper kernels only, and transformers enables it on any GPU once it is installed.
  The actor therefore uses FA3 on Hopper and FA2 on every other GPU, and also on Hopper when FA3 cannot be imported, without a warning.
  FlashAttention-4, the Blackwell counterpart of FA3, needs transformers 5, which vLLM 0.18 does not allow.
  Hopper and other GPUs thus train with different attention kernels, so compare results within one GPU generation.
- **int4 weight rungs.**
  On Hopper, calls of 64 rows or more go to vLLM's Machete kernel and narrower calls go to Marlin.
  vLLM builds Machete for sm_90a only, so on other GPUs every call runs on Marlin, as vLLM itself does there.
  Blackwell runs Marlin from PTX that the driver compiles on first load.
- **`fp8-blk`.**
  On Hopper the GEMM is FlashInfer's block-scaled FP8 kernel, which hands calls of 32 rows or more to DeepGEMM.
  vLLM enables that path on sm_90 only, so Blackwell runs vLLM's CUTLASS SM100 block-scaled kernel instead.
  Ampere has no FP8 tensor cores, and vLLM's block-scaled FP8 kernels need SM90 or SM100.
- **Machines with different GPU generations.**
  A kernel built on first use is cached under a name derived from its sources and flags, not from the GPU it was built for.
  When the cache directory is shared, give each GPU generation its own `KV4RL_CACHE_DIR`, or a build for one generation is loaded on another and fails.
- **Other platforms.**
  `setup_env.sh` installs x86-64 packages only, so Grace-based systems (GH200, GB200) are not covered.
  Ada, RTX Blackwell and older generations have not been assessed.

## Repository layout

```text
scripts/
  setup_env.sh          # builds .venv, CUDA 12.8 toolkit, DeepGEMM, and CUTLASS/vLLM headers
  env.sh                # sets PATH and CUDA_HOME for the local environment
  grpo.sh               # launches a single GRPO run (python3 or torchrun)
  run_exp.sh            # lock-coordinated multi-seed experiment grid
src/kv4rl/
  engine/               # built-in TP rollout engine (paged KV cache, CUDA graphs, VMM)
    native/             # JIT-compiled CUDA/CUTLASS kernels (int4_kv, w4a8, w8a8)
    triton/             # Triton kernels for KV cache and sampling
  quant/                # quantization specs, weight packing, and AWQ scale search
  rlvr/                 # FSDP2 GRPO trainer, partial rollout, eval benchmarks, arm comparison
```

## Third-party code

- The fused linear cross-entropy kernels under `src/kv4rl/rlvr/triton` are adapted from [verl](https://github.com/volcengine/verl) (Apache-2.0).
- The CUDA extensions build against [CUTLASS](https://github.com/NVIDIA/cutlass) (BSD-3-Clause) and [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0) headers; `src/kv4rl/engine/native/w4a8/csrc/mixed_input_mainloop.hpp` adapts CUTLASS's SM90 mixed-input mainloop.
- The INT4 weight GEMMs call vLLM's Marlin and Machete kernels.

## Citation

If you find this repository useful, please cite:

```bibtex
@article{park2026kv4rl,
  title={KV4-RL: Unlocking Faster Asynchronous Rollouts for RLVR with INT4 KV Cache Quantization},
  author={Park, Sihwan and Kim, Sung-Yub and Jang, Doohyuk and Yang, Eunho},
  journal={arXiv preprint arXiv:2610.14448},
  year={2026}
}
```

## License

MIT. See [LICENSE](LICENSE) for details.
