#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/grpo.sh [DEVICES] [extra trainer args...]
  DEVICES is a comma-separated GPU list (default 0,1,2,3); more than one GPU launches torchrun.

Environment overrides (defaults shown):
  MODEL_NAME=Qwen/Qwen3-4B-Base
  MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=16384
  TEMPERATURE=1.0 TOP_P=1.0 TOP_K=-1
  NUM_ITERATIONS=600 TRAIN_BATCH_SIZE=128 NUM_GENERATIONS=8 PPO_MINI_BATCH_SIZE=TRAIN_BATCH_SIZE PPO_EPOCHS=1
  LR=1e-6 LR_WARMUP_RATIO=10/NUM_ITERATIONS WEIGHT_DECAY=0.01 MAX_GRAD_NORM=1.0 KL_COEF=0
  ROLLOUT_TP_SIZE=2          weight/activation rungs need ROLLOUT_TP_SIZE>1; a single-GPU run needs ROLLOUT_TP_SIZE=1
  PARTIAL_ROLLOUT=1 MAX_STALENESS=12 ROLLOUT_OVERSUBSCRIBE=1.0
  ROLLOUT_CORRECTION=tis TIS_CLIP=5 LOG_BEHAVIOR_LOGPROBS=1
  ENGINE_KV_QUANT=none       none | fp8 | int4-g128-rotk | int4-g128-rotk-s<sink>w<window>-sidei8 | int8-g128-rotk
  ENGINE_WEIGHT_QUANT=none   none | fp8 | fp8-blk | int8-rot[-b256] | int4-g128 | int4-g128-awq | int4-g128-fp8s
  ENGINE_ACT_QUANT=none      none | fp8 | fp8-blk | int8-rot[-b256]
  ENGINE_WEIGHT_QUANT_SCALES=  scales file from `python -m kv4rl.quant.awq` (int4-g128-awq only)
  EVAL_STEPS=100 EVAL_FORCE_BF16=1 EVAL_MAX_EXAMPLES=0
  EVAL_TASKS="math aime24 aime25" EVAL_FINAL_TASKS="amc23 olympiadbench minervamath"
  EVAL_MATH_K=8 EVAL_AIME_K=32 EVAL_AMC_K=32 EVAL_OLYMPIAD_K=8 EVAL_MINERVA_K=8
  EVAL_AIME_TEMPERATURE=0.6 EVAL_AIME_TOP_P=0.95
  EVAL_MAX_RESPONSE_LENGTH=MAX_RESPONSE_LENGTH EVAL_MAX_PROMPT_LENGTH=2048
  OUTPUT_DIR=outputs/grpo SAVE_STEPS=50 SAVE_FINAL=1 MAX_CKPT_TO_KEEP=0 RESUME_FROM= SEED=42
  REPORT_TO=none             none | wandb; wandb reads WANDB_API_KEY, WANDB_PROJECT, WANDB_ENTITY,
                             WANDB_NAME, WANDB_RUN_GROUP and WANDB_TAGS from the environment
  KV4RL_CACHE_DIR (default ~/.cache/kv4rl) holds JIT builds; KV4RL_CUTLASS_DIR (default
  <repo>/third_party/cutlass, CUTLASS v4.2.1) and KV4RL_VLLM_CSRC_DIR (default
  <repo>/third_party/vllm/csrc, vLLM v0.18.0 source) are read only when an fp8, fp8-blk,
  int8-rot or int4-g128-fp8s rung is built.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [[ $# -gt 0 && "${1:0:1}" != "-" ]]; then
    DEVICES="$1"
    shift
fi
export CUDA_VISIBLE_DEVICES="$DEVICES"
IFS=',' read -ra gpus <<< "$DEVICES"
if [[ ${#gpus[@]} -gt 1 ]]; then
    launcher=(torchrun --standalone --nproc_per_node="${#gpus[@]}")
else
    launcher=(python3 -u)
fi

NUM_ITERATIONS="${NUM_ITERATIONS:-600}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-16384}"
LR_WARMUP_RATIO="${LR_WARMUP_RATIO:-$(python3 -c "print(10 / $NUM_ITERATIONS)")}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/grpo}"
# One compile cache per run: a cache shared across runs can change the compiled kernels.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$(realpath -m "$OUTPUT_DIR")/torchinductor}"

cmd=(
    -m kv4rl.rlvr.main
    --model_name "${MODEL_NAME:-Qwen/Qwen3-4B-Base}"
    --max_prompt_length "${MAX_PROMPT_LENGTH:-1024}"
    --max_response_length "$MAX_RESPONSE_LENGTH"
    --temperature "${TEMPERATURE:-1.0}"
    --top_p "${TOP_P:-1.0}"
    --top_k "${TOP_K:--1}"
    --num_iterations "$NUM_ITERATIONS"
    --train_batch_size "$TRAIN_BATCH_SIZE"
    --num_generations "${NUM_GENERATIONS:-8}"
    --ppo_mini_batch_size "${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
    --ppo_epochs "${PPO_EPOCHS:-1}"
    --learning_rate "${LR:-1e-6}"
    --lr_warmup_ratio "$LR_WARMUP_RATIO"
    --weight_decay "${WEIGHT_DECAY:-0.01}"
    --max_grad_norm "${MAX_GRAD_NORM:-1.0}"
    --kl_coef "${KL_COEF:-0}"
    --rollout_tp_size "${ROLLOUT_TP_SIZE:-2}"
    --partial_rollout "${PARTIAL_ROLLOUT:-1}"
    --max_staleness "${MAX_STALENESS:-12}"
    --rollout_oversubscribe "${ROLLOUT_OVERSUBSCRIBE:-1.0}"
    --rollout_correction "${ROLLOUT_CORRECTION:-tis}"
    --tis_clip "${TIS_CLIP:-5}"
    --log_behavior_logprobs "${LOG_BEHAVIOR_LOGPROBS:-1}"
    --engine_kv_quant "${ENGINE_KV_QUANT:-none}"
    --engine_act_quant "${ENGINE_ACT_QUANT:-none}"
    --engine_weight_quant "${ENGINE_WEIGHT_QUANT:-none}"
    --engine_weight_quant_scales "${ENGINE_WEIGHT_QUANT_SCALES:-}"
    --eval_steps "${EVAL_STEPS:-100}"
    --eval_force_bf16 "${EVAL_FORCE_BF16:-1}"
    --eval_max_examples "${EVAL_MAX_EXAMPLES:-0}"
    --eval_math_k "${EVAL_MATH_K:-8}"
    --eval_aime_k "${EVAL_AIME_K:-32}"
    --eval_amc_k "${EVAL_AMC_K:-32}"
    --eval_olympiad_k "${EVAL_OLYMPIAD_K:-8}"
    --eval_minerva_k "${EVAL_MINERVA_K:-8}"
    --eval_aime_temperature "${EVAL_AIME_TEMPERATURE:-0.6}"
    --eval_aime_top_p "${EVAL_AIME_TOP_P:-0.95}"
    --eval_max_response_length "${EVAL_MAX_RESPONSE_LENGTH:-$MAX_RESPONSE_LENGTH}"
    --eval_max_prompt_length "${EVAL_MAX_PROMPT_LENGTH:-2048}"
    --output_dir "$OUTPUT_DIR"
    --save_steps "${SAVE_STEPS:-50}"
    --save_final "${SAVE_FINAL:-1}"
    --max_ckpt_to_keep "${MAX_CKPT_TO_KEEP:-0}"
    --report_to "${REPORT_TO:-none}"
    --seed "${SEED:-42}"
)
# shellcheck disable=SC2086
cmd+=(--eval_tasks ${EVAL_TASKS:-math aime24 aime25})
EVAL_FINAL_TASKS="${EVAL_FINAL_TASKS-amc23 olympiadbench minervamath}"
if [[ -n "$EVAL_FINAL_TASKS" ]]; then
    # shellcheck disable=SC2086
    cmd+=(--eval_final_tasks $EVAL_FINAL_TASKS)
fi
if [[ -n "${RESUME_FROM:-}" ]]; then
    cmd+=(--resume_from "$RESUME_FROM")
fi

"${launcher[@]}" "${cmd[@]}" "$@"
