#!/bin/bash
set -euo pipefail

# Build the EP against the prebuilt ONNX Runtime SDK (or a user-provided override).
# bash build.sh <platform> <build_type> [--release] [extra_cmake_args...]
usage() {
    echo "Usage: $0 <riscv64|x86_64|riscv64.clang|riscv64.ohos> <build_type> [--release] [extra_cmake_args...]" >&2
    echo "Optional: set ONNXRUNTIME_INSTALL_DIR or pass -DONNXRUNTIME_INSTALL_DIR=<SDK prefix> to override the prebuilt SDK." >&2
}
if [[ $# -lt 2 ]]; then
    usage
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARC_PLATFORM=$1
BUILD_TYPE=$2
shift 2
RELEASE_BUILD=0
ORT_INSTALL_DIR="${ONNXRUNTIME_INSTALL_DIR:-}"
EXTRA_CMAKE_ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --release) RELEASE_BUILD=1 ;;
        -DONNXRUNTIME_INSTALL_DIR=*|-DONNXRUNTIME_INSTALL_DIR:PATH=*) ORT_INSTALL_DIR="${arg#*=}" ;;
        *) EXTRA_CMAKE_ARGS+=("${arg}") ;;
    esac
done
case "${BUILD_TYPE}" in
    Release|Debug|RelWithDebInfo|MinSizeRel) ;;
    *) echo "Unknown build type: ${BUILD_TYPE}" >&2; exit 1 ;;
esac
CMAKE_TOOLCHAIN_FILE=""
EP_EXTRA_CMAKE_ARGS=()
case "${ARC_PLATFORM}" in
    riscv64)
        EP_BUILD_ARCH=rv64
        CMAKE_TOOLCHAIN_FILE="${EP_ROOT}/cmake/linux_riscv64.toolchain.cmake"
        ;;
    riscv64.clang)
        EP_BUILD_ARCH=rv64-clang
        CMAKE_TOOLCHAIN_FILE="${EP_ROOT}/cmake/linux_riscv64.clang.toolchain.cmake"
        ;;
    riscv64.ohos)
        EP_BUILD_ARCH=rv64-ohos
        CMAKE_TOOLCHAIN_FILE="${EP_ROOT}/cmake/oh_riscv64.toolchain.cmake"
        EP_EXTRA_CMAKE_ARGS+=("-DSPACEMIT_BUILD_OHOS=ON")
        ;;
    x86_64) EP_BUILD_ARCH=x86_64 ;;
    *) usage; exit 1 ;;
esac
CMAKE_ARGS=("-DCMAKE_BUILD_TYPE=${BUILD_TYPE}")
if [[ -n "${ORT_INSTALL_DIR}" ]]; then
    if [[ ! -d "${ORT_INSTALL_DIR}" ]]; then
        echo "ONNXRUNTIME_INSTALL_DIR must point to an installed ONNX Runtime SDK: ${ORT_INSTALL_DIR}" >&2
        exit 1
    fi
    ORT_INSTALL_DIR="$(cd "${ORT_INSTALL_DIR}" && pwd)"
    CMAKE_ARGS+=("-DONNXRUNTIME_INSTALL_DIR=${ORT_INSTALL_DIR}")
fi
BUILD_DIR="${SPACEMIT_EP_BUILD_ROOT:-${EP_ROOT}/build}/${EP_BUILD_ARCH}/${BUILD_TYPE}"
mkdir -p "${BUILD_DIR}"
BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"
if [[ -n "${CMAKE_TOOLCHAIN_FILE}" ]]; then
    CMAKE_ARGS+=("-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
fi
if [[ ${RELEASE_BUILD} -eq 1 ]]; then
    CMAKE_ARGS+=("-DSPACEMIT_EP_BUILD_TESTS=OFF"
        "-DSPACEMIT_EP_KERNEL_DEBUG_PROFILE=OFF" "-DSPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL=OFF"
        "-DSPACEMIT_EP_BUILD_DUMP_IO_TENSOR=OFF" "-DSPACEMIT_EP_BUILD_BENCHMARKS=OFF")
else
    CMAKE_ARGS+=("-DSPACEMIT_EP_BUILD_TESTS=ON"
        "-DSPACEMIT_EP_BUILD_BENCHMARKS=ON")
fi
CMAKE_ARGS+=("-DSPACEMIT_EP_BUILD_TOOLS=ON" "-DSPACEMIT_EP_BUILD_SAMPLES=ON" "-DSPACEMIT_EP_BUILD_PYTHON=ON"
    "-DCMAKE_INSTALL_PREFIX=${SPACEMIT_EP_INSTALL_DIR:-${BUILD_DIR}/installed}")
cmake -S "${EP_ROOT}" -B "${BUILD_DIR}" "${CMAKE_ARGS[@]}" "${EP_EXTRA_CMAKE_ARGS[@]}" "${EXTRA_CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN)}"
cmake --install "${BUILD_DIR}" --config "${BUILD_TYPE}"
