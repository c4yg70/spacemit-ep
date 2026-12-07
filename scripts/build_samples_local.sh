#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_TYPE=Release
if [[ $# -gt 0 && "$1" != -* ]]; then
    BUILD_TYPE=$1
    shift
fi
SAMPLES_SRC_DIR="${RELEASE_ROOT}/samples"
if [[ ! -f "${SAMPLES_SRC_DIR}/CMakeLists.txt" ]]; then
    SAMPLES_SRC_DIR="${RELEASE_ROOT}"
fi
BUILD_DIR="${RELEASE_ROOT}/build/local"
cmake -S "${SAMPLES_SRC_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" "$@"
cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN)}"
