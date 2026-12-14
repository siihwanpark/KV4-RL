# shellcheck shell=bash
# Source this file to run KV4-RL in the environment scripts/setup_env.sh builds:
#
#   source scripts/env.sh
#
# The venv's bin leads PATH, so python3 and torchrun in scripts/grpo.sh are the venv's. CUDA_HOME is
# the CUDA 12.8 toolkit in third_party/cuda: the engine's CUDA extensions, DeepGEMM and flashinfer
# compile kernels on first use, with an nvcc of the same CUDA major as torch.

KV4RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME="$KV4RL_ROOT/third_party/cuda"
export PATH="$CUDA_HOME/bin:$KV4RL_ROOT/.venv/bin:$PATH"
