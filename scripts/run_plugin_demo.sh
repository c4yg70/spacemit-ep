#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
# Run packaged custom-op demos natively or with RISCV_QEMU_ROOT_PATH set.
# Usage: bash run_plugin_demo.sh [release_root] [plugin_so]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${1:-${SCRIPT_DIR}/..}" && pwd)"
PLUGIN_SO="${2:-${RELEASE_ROOT}/build_plugin/libcustom_plugin.so}"
EP_LIB="${RELEASE_ROOT}/lib/libonnxruntime_ep_spacemit.so"
PERF="${RELEASE_ROOT}/bin/onnxruntime_perf_test"
MODEL_DIR="${RELEASE_ROOT}/plugin/test_files"
for required in "${PLUGIN_SO}" "${EP_LIB}" "${PERF}"; do
    if [[ ! -f "${required}" ]]; then
        echo "Required file not found: ${required}" >&2
        exit 1
    fi
done
RUNNER=()
LIBRARY_PATH="${RELEASE_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
if [[ -n "${RISCV_QEMU_ROOT_PATH:-}" ]]; then
    : "${RISCV_ROOT_PATH:?set RISCV_ROOT_PATH to the target toolchain root}"
    RUNNER=("${RISCV_QEMU_ROOT_PATH}/bin/qemu-riscv64" -L "${RISCV_ROOT_PATH}/sysroot"
        -cpu "${QEMU_CPU:-max,vlen=1024,elen=64,vext_spec=v1.0}"
        -E "LD_LIBRARY_PATH=${LIBRARY_PATH}:${RISCV_ROOT_PATH}/sysroot/lib:${RISCV_ROOT_PATH}/sysroot/usr/lib")
else
    export LD_LIBRARY_PATH="${LIBRARY_PATH}"
fi
export SPERT_BACKEND="${SPERT_BACKEND:-spacemit-k3}"
for model in qdq_blk ln_qgelu; do
    MODEL_FILE="${MODEL_DIR}/${model}.onnx"
    if [[ ! -f "${MODEL_FILE}" ]]; then
        echo "Model not found: ${MODEL_FILE}" >&2
        exit 1
    fi
    echo "Running ${model}.onnx"
    "${RUNNER[@]}" "${PERF}" "${MODEL_FILE}" -r 1 -x 1 -S 1 -s -c 1 \
        --plugin_ep_libs "spacemit_ep|${EP_LIB}" --plugin_eps SpacemiTExecutionProvider \
        --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default_legacy SPACEMIT_EP_PLUGIN_LIB|${PLUGIN_SO}" --R "${PLUGIN_SO}" -I
done
echo "All plugin validation runs completed."
