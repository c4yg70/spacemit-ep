#!/bin/bash
set -euo pipefail

# bash release-build-spacemit-ort.sh <platform> [build_type] [extra_cmake_args...]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARC_PLATFORM=${1:?Usage: $0 <riscv64|x86_64|riscv64.clang|riscv64.ohos> [build_type] [extra_cmake_args...]}
shift
BUILD_TYPE=Release
if [[ $# -gt 0 && "$1" != -* ]]; then
    BUILD_TYPE=$1
    shift
fi
exec bash "${SCRIPT_DIR}/build.sh" "${ARC_PLATFORM}" "${BUILD_TYPE}" --release "$@"
