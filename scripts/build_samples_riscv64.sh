#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_TYPE=Release
if [[ $# -gt 0 && "$1" != -* ]]; then
    BUILD_TYPE=$1
    shift
fi
TOOLCHAIN_FILE="${CMAKE_TOOLCHAIN_FILE:-}"
if [[ -z "${TOOLCHAIN_FILE}" ]]; then
    for candidate in "${RELEASE_ROOT}/scripts/"*.toolchain.cmake; do
        if [[ -f "${candidate}" ]]; then
            TOOLCHAIN_FILE="${candidate}"
            break
        fi
    done
fi
if [[ ! -f "${TOOLCHAIN_FILE}" ]]; then
    echo "Set CMAKE_TOOLCHAIN_FILE or use a release package containing its RISC-V toolchain." >&2
    exit 1
fi
SAMPLES_SRC_DIR="${RELEASE_ROOT}/samples"
if [[ ! -f "${SAMPLES_SRC_DIR}/CMakeLists.txt" ]]; then
    SAMPLES_SRC_DIR="${RELEASE_ROOT}"
fi
BUILD_DIR="${RELEASE_ROOT}/build/riscv64"
cmake -S "${SAMPLES_SRC_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN_FILE}" "$@"
cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN)}"
