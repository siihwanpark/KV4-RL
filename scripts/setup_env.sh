#!/usr/bin/env bash
# Build the KV4-RL environment on a machine that has only an NVIDIA driver, git, curl, tar/xz and g++.
#
#   bash scripts/setup_env.sh
#
# Everything lands inside this repo, and both places are gitignored: the Python 3.12 venv in .venv,
# and in third_party/ the CUDA 12.8 toolkit, DeepGEMM, and the CUTLASS and vLLM source trees. Outside
# it only uv's own files are written: uv in ~/.local/bin when it is missing (shell profiles are left
# alone), its Python 3.12, and its download cache. Every step is idempotent, so a rerun resumes after
# a failed step. Afterwards, `source scripts/env.sh` in each shell.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=env.sh
source "$SCRIPT_DIR/env.sh"
PYTHON="$KV4RL_ROOT/.venv/bin/python"
THIRD_PARTY="$KV4RL_ROOT/third_party"
# The uv cache and the venv may sit on different filesystems, where uv's default hardlink fails.
export UV_LINK_MODE=copy

CUDA_VERSION=12.8.1
DEEPGEMM_COMMIT=559d79fb6994a58b8a15b4b93bf13ccc16edf247  # DeepGEMM 2.6.1

# pip's CUDA 12 wheels carry ptxas but no nvcc, so the toolkit is assembled from NVIDIA's
# redistributable archives: the compiler and runtime, plus the libraries whose headers torch's
# extension headers include. Only those headers are unpacked, since torch brings the libraries.
CUDA_COMPONENTS=(cuda_nvcc cuda_cudart cuda_cccl cuda_cuobjdump cuda_nvrtc cuda_nvtx cuda_profiler_api)
CUDA_HEADER_COMPONENTS=(libcublas libcusparse libcusolver libcurand)

pip_install() {
    uv pip install --python "$PYTHON" "$@"
}

installed_version() {
    "$PYTHON" -c "import importlib.metadata as m; print(m.version('$1'))" 2>/dev/null || true
}

step() {
    local name=$1 t0=$SECONDS
    shift
    echo "[setup_env] $name"
    "$@"
    echo "[setup_env] $name done in $((SECONDS - t0)) s"
}

check_tools() {
    local missing=() tool
    for tool in git curl tar xz g++; do
        command -v "$tool" >/dev/null || missing+=("$tool")
    done
    if ((${#missing[@]})); then
        echo "[setup_env] missing ${missing[*]}; on Ubuntu: apt-get install git curl xz-utils g++" >&2
        return 1
    fi
}

# Appended rather than prepended, so nothing else in ~/.local/bin shadows the venv or the toolkit.
install_uv() {
    command -v uv >/dev/null && return
    export PATH="$PATH:$HOME/.local/bin"
    command -v uv >/dev/null && return
    curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
}

make_venv() {
    # uv's own CPython ships Python.h, which DeepGEMM's build needs; a system python3.12 often lacks it.
    [[ -x "$PYTHON" ]] || uv venv --python 3.12 --managed-python "$KV4RL_ROOT/.venv"
}

# The archives are unpacked into $CUDA_HOME.partial, which moves into place only once all of them
# have, so a rerun after a failed download starts the toolkit over instead of accepting part of it.
install_cuda_toolkit() {
    if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
        local redist=https://developer.download.nvidia.com/compute/cuda/redist
        local partial="$CUDA_HOME.partial" entries name path sha256 members
        entries="$(curl -fsSL "$redist/redistrib_$CUDA_VERSION.json" | "$PYTHON" -c '
import json, sys
manifest = json.load(sys.stdin)
for name in sys.argv[1:]:
    archive = manifest[name]["linux-x86_64"]
    print(name, archive["relative_path"], archive["sha256"])' \
            "${CUDA_COMPONENTS[@]}" "${CUDA_HEADER_COMPONENTS[@]}")"
        rm -rf "$partial"
        mkdir -p "$partial"
        while read -r name path sha256; do
            curl -fsSL -o "$partial/archive.tar.xz" "$redist/$path"
            echo "$sha256  $partial/archive.tar.xz" | sha256sum --check --quiet
            members=()
            [[ " ${CUDA_HEADER_COMPONENTS[*]} " == *" $name "* ]] && members=(--wildcards "*/include/*")
            tar -xJf "$partial/archive.tar.xz" -C "$partial" --strip-components=1 "${members[@]}"
        done <<< "$entries"
        rm "$partial/archive.tar.xz"
        # torch's cpp_extension and DeepGEMM link -lcudart from lib64, as in an installed toolkit.
        ln -s lib "$partial/lib64"
        mv -T "$partial" "$CUDA_HOME"
    fi
    "$CUDA_HOME/bin/nvcc" --version | grep -q "release 12.8," || {
        echo "[setup_env] $CUDA_HOME/bin/nvcc is not CUDA 12.8" >&2
        return 1
    }
}

install_requirements() {
    pip_install -r "$KV4RL_ROOT/requirements.txt"
}

# Clone a source tree at a fixed ref; an existing tree must already be at that ref. The clone is built
# in $dir.partial and moved into place only once its checkout and submodules succeed, so a rerun after
# a failed fetch starts it over instead of accepting a half-built tree.
fetch_tree() {
    local dir=$1 url=$2 ref=$3
    if [[ ! -d "$dir/.git" ]]; then
        rm -rf "$dir.partial"
        git clone --filter=blob:none --no-checkout "$url" "$dir.partial"
        git -C "$dir.partial" checkout --quiet "$ref"
        git -C "$dir.partial" submodule update --init --recursive --filter=blob:none
        mv -T "$dir.partial" "$dir"
    fi
    local want have
    want="$(git -C "$dir" rev-parse "$ref^{commit}")"
    have="$(git -C "$dir" rev-parse HEAD)"
    if [[ "$have" != "$want" ]]; then
        echo "[setup_env] $dir is at $have, expected $ref ($want)" >&2
        return 1
    fi
}

# vLLM's blockwise fp8 GEMM, which the fp8-blk rung calls, hands batches of 32 rows or more to
# DeepGEMM and fails without it. The deep-gemm on PyPI is an unrelated package, so it is built here.
install_deep_gemm() {
    local dir="$THIRD_PARTY/DeepGEMM"
    fetch_tree "$dir" https://github.com/deepseek-ai/DeepGEMM.git "$DEEPGEMM_COMMIT"
    [[ "$(installed_version deep_gemm)" == *"+${DEEPGEMM_COMMIT:0:7}" ]] && return
    # Mirrors DeepGEMM's install.sh with the venv's python and uv in place of `pip`.
    pip_install setuptools wheel
    (cd "$dir" && rm -rf build dist ./*.egg-info && "$PYTHON" setup.py bdist_wheel)
    pip_install --reinstall-package deep_gemm "$dir"/dist/deep_gemm-*.whl
}

# Read only for their headers, when the engine compiles its own CUTLASS GEMMs on first use.
fetch_sources() {
    fetch_tree "$THIRD_PARTY/cutlass" https://github.com/NVIDIA/cutlass.git v4.2.1
    fetch_tree "$THIRD_PARTY/vllm" https://github.com/vllm-project/vllm.git v0.18.0
}

step "tools" check_tools
step "uv" install_uv
mkdir -p "$THIRD_PARTY"
step "venv $KV4RL_ROOT/.venv" make_venv
step "CUDA $CUDA_VERSION toolkit" install_cuda_toolkit
step "requirements.txt" install_requirements
step "DeepGEMM $DEEPGEMM_COMMIT (source build)" install_deep_gemm
step "CUTLASS v4.2.1 and vLLM v0.18.0 source trees" fetch_sources
uv pip check --python "$PYTHON"
echo "[setup_env] done; run 'source scripts/env.sh' in each shell before scripts/grpo.sh"
