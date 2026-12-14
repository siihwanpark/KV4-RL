#!/usr/bin/env bash
# GRPO without the KL term over model x KV quant x seed. Each launcher runs, on its four GPUs, the next
# cell no other launcher holds, so several launchers share one grid.
#
#   bash scripts/run_exp.sh [DEVICES]                                      # DEVICES defaults to 0,1,2,3
#   bash scripts/run_exp.sh 0,1,2,3 & bash scripts/run_exp.sh 4,5,6,7 &     # two launchers, one 8-GPU node
#   MODELS=4b QUANTS=kv4 SEEDS=42 bash scripts/run_exp.sh                   # another subset
#   DRY_RUN=1 bash scripts/run_exp.sh                                       # show what each cell would do
#
# The grid is MODELS (8b) x QUANTS (bf16 kv4) x SEEDS (42 43 44). MODELS also takes 4b, and QUANTS takes
# kv8i (INT8 KV) and bandi8 (INT4 KV with a sink16 + window128 INT8 band). Seeds go outermost and quants
# innermost, so the arms of one seed start side by side. Every cell is T128 G8 M16384 (128 prompts, 8
# samples each, responses up to 16,384 tokens), 400 updates with 10 warmup updates, and kl_coef 0, which
# also drops the reference model. Everything else is scripts/grpo.sh's default. Each cell writes its
# training metrics and evaluations to files in its directory, and with WANDB_API_KEY set also logs them to
# Weights & Biases as a run named after the cell, grouped by model and quant; python -m kv4rl.rlvr.compare
# then compares the arms from the cells' eval_problems.jsonl.
#
# A cell lives in $EXP_ROOT/<cell>/ and is held through the lock file $EXP_ROOT/<cell>.lock while it
# trains; the lock drops when its holder exits or dies. A cell whose final/ is complete is skipped. Any
# other cell resumes from its newest complete checkpoint, or starts over if it has none, so relaunching
# the script continues whatever a crash left. Resume bundles are saved every 50 updates and only the
# newest is kept, besides final/. A failed cell does not stop the grid: the script lists the cells it
# could not finish and exits non-zero.
set -euo pipefail

# Set WANDB_API_KEY in the environment to log to Weights & Biases; leave unset to log locally only.
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT="${WANDB_PROJECT:-kv4-rl}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
# shellcheck source-path=SCRIPTDIR source=env.sh
source scripts/env.sh

DEVICES="${1:-0,1,2,3}"
MODELS="${MODELS:-8b}"
QUANTS="${QUANTS:-bf16 kv4}"
SEEDS="${SEEDS:-42 43 44}"
EXP_ROOT="${EXP_ROOT:-outputs/exp}"
DRY_RUN="${DRY_RUN:-0}"

declare -A MODEL_NAMES=([4b]=Qwen/Qwen3-4B-Base [8b]=Qwen/Qwen3-8B-Base)
declare -A KV_RUNGS=(
    [bf16]=none
    [kv8i]=int8-g128-rotk
    [kv4]=int4-g128-rotk
    [bandi8]=int4-g128-rotk-s16w128-sidei8
)

die() {
    echo "[exp] $*" >&2
    exit 2
}

for model in $MODELS; do
    [[ -n "${MODEL_NAMES[$model]:-}" ]] || die "unknown model '$model' (4b | 8b)"
done
for quant in $QUANTS; do
    [[ -n "${KV_RUNGS[$quant]:-}" ]] || die "unknown quant '$quant' (bf16 | kv8i | kv4 | bandi8)"
done
for seed in $SEEDS; do
    [[ "$seed" =~ ^[0-9]+$ ]] || die "a seed must be an integer, got '$seed'"
done
IFS=, read -ra gpus <<< "$DEVICES"
(( ${#gpus[@]} == 4 )) || die "the recipe runs dp2 x tp2 and needs four GPUs, got '$DEVICES'"

if [[ "$DRY_RUN" != 1 ]]; then
    # A second job on these cards would run both out of memory, so refuse to start next to one.
    occupied=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    for gpu in "${gpus[@]}"; do
        IFS=, read -r uuid used <<< "$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used \
                                        --format=csv,noheader,nounits)"
        if [[ "$occupied" == *"$uuid"* ]] || (( used >= 2048 )); then
            die "GPU $gpu is busy; wait for its job to finish"
        fi
    done
    mkdir -p "$EXP_ROOT"
fi

# Shared by every cell. kl_coef 0 removes the KL term, and with it the reference model.
export KL_COEF=0
export TRAIN_BATCH_SIZE=128 NUM_GENERATIONS=8 MAX_RESPONSE_LENGTH=16384
export NUM_ITERATIONS=400 LR_WARMUP_RATIO=0.025   # 10 of the 400 updates
if [[ -n "$WANDB_API_KEY" ]]; then
    export REPORT_TO=wandb
else
    export REPORT_TO=none
    echo "[exp] WANDB_API_KEY is empty, so the cells log to their own directories only" >&2
fi
# The newest resume bundle is all a resume needs, and the in-loop evaluations run during training.
export MAX_CKPT_TO_KEEP="${MAX_CKPT_TO_KEEP:-1}"

# The newest checkpoint-N under $1 whose bundle was marked complete, or nothing.
latest_checkpoint() {
    local dir step best="" best_step=-1
    for dir in "$1"/checkpoint-*; do
        [[ -f "$dir/complete" ]] || continue
        step=${dir##*-}
        if [[ "$step" =~ ^[0-9]+$ ]] && (( step > best_step )); then
            best_step=$step
            best=$dir
        fi
    done
    echo "$best"
}

run_cell() {
    local model=$1 quant=$2 seed=$3
    local cell="$model-T128G8M16384-$quant-s$seed"
    local out="$EXP_ROOT/$cell" lock_file="$EXP_ROOT/$cell.lock" lock resume action rc=0
    if [[ -f "$out/final/complete" ]]; then
        echo "[exp] $cell: finished, skipped"
        return 0
    fi
    if [[ "$DRY_RUN" == 1 ]]; then
        # Probes an existing lock without creating one; the probe lets go at once.
        if [[ -e "$lock_file" ]] && ! flock -n "$lock_file" true; then
            echo "[exp] $cell: held by another launcher"
            return 0
        fi
        resume=$(latest_checkpoint "$out")
        echo "[exp] $cell: would ${resume:+resume from }${resume:-start}"
        return 0
    fi
    exec {lock}>"$lock_file"
    if ! flock -n "$lock"; then
        exec {lock}>&-
        echo "[exp] $cell: held by another launcher, skipped"
        return 0
    fi
    # Checked again under the lock: another launcher may have finished the cell since the first check.
    if [[ -f "$out/final/complete" ]]; then
        exec {lock}>&-
        echo "[exp] $cell: finished, skipped"
        return 0
    fi
    resume=$(latest_checkpoint "$out")
    if [[ -n "$resume" ]]; then
        action="resumes from $resume"
    else
        action="starts"
        # Nothing to resume from: set the earlier attempt aside with its logs and start clean.
        if [[ -e "$out" ]]; then
            mv "$out" "$out.aborted-$(date +%Y%m%d-%H%M%S)"
        fi
        mkdir -p "$out"
        git rev-parse HEAD > "$out/source-head.txt"
        # Record local edits to source, launcher, and dependencies.
        git diff HEAD -- src scripts/grpo.sh requirements.txt > "$out/source.patch"
    fi
    echo "[exp] $(date '+%F %T') $cell $action"
    echo "=== $(date '+%F %T') $(hostname) head $(git rev-parse --short HEAD), $action" >> "$out/train.log"
    MODEL_NAME="${MODEL_NAMES[$model]}" ENGINE_KV_QUANT="${KV_RUNGS[$quant]}" SEED="$seed" \
        OUTPUT_DIR="$out" RESUME_FROM="$resume" WANDB_NAME="$cell" WANDB_RUN_GROUP="$model-$quant" \
        WANDB_TAGS="$model,$quant,s$seed" \
        bash scripts/grpo.sh "$DEVICES" >> "$out/train.log" 2>&1 || rc=$?
    exec {lock}>&-
    if (( rc != 0 )); then
        echo "[exp] $(date '+%F %T') $cell failed (rc=$rc); see $out/train.log" >&2
        return 1
    fi
    echo "[exp] $(date '+%F %T') $cell finished"
}

failed=()
for seed in $SEEDS; do
    for model in $MODELS; do
        for quant in $QUANTS; do
            run_cell "$model" "$quant" "$seed" || failed+=("$model-$quant-s$seed")
        done
    done
done
if (( ${#failed[@]} )); then
    echo "[exp] failed: ${failed[*]}; relaunching resumes them" >&2
    exit 1
fi
if [[ "$DRY_RUN" == 1 ]]; then
    echo "[exp] dry run: nothing was started"
else
    echo "[exp] no cell left for this launcher"
fi
