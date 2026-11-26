#!/bin/bash
set -euo pipefail

# Build the EP against the prebuilt ONNX Runtime SDK (or a user-provided override).
# bash build.sh <platform> <build_type> [--release] [extra_cmake_args...]
usage() {
    echo "Usage: $0 <riscv64|x86_64|riscv64.clang|riscv64.ohos> <build_type> [--release] [--with-spine-mlir] [extra_cmake_args...]" >&2
    echo "Optional: set ONNXRUNTIME_INSTALL_DIR or pass -DONNXRUNTIME_INSTALL_DIR=<SDK prefix> to override the prebuilt SDK." >&2
    echo "--with-spine-mlir enables the spine_mlir backend (host builds only;" >&2
    echo "a riscv64 cross build ignores it and never ships MLIR). It requires" >&2
    echo "SPINE_MLIR_LLVM_DIR (environment or -D) pointing at the prebuilt" >&2
    echo "LLVM/MLIR toolchain and the thirdparty/spine-mlir submodule." >&2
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
WITH_SPINE_MLIR=0
ORT_INSTALL_DIR="${ONNXRUNTIME_INSTALL_DIR:-}"
EXTRA_CMAKE_ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --release) RELEASE_BUILD=1 ;;
        --with-spine-mlir) WITH_SPINE_MLIR=1 ;;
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
if [[ ${WITH_SPINE_MLIR} -eq 1 ]]; then
    if [[ "${EP_BUILD_ARCH}" != "x86_64" ]]; then
        echo "Ignoring --with-spine-mlir: the MLIR backend only ships in x86_64 host builds." >&2
        WITH_SPINE_MLIR=0
    fi
fi
if [[ ${WITH_SPINE_MLIR} -eq 1 && -z "${SPINE_MLIR_LLVM_DIR:-}" ]]; then
    # The directory may also arrive as -DSPINE_MLIR_LLVM_DIR in the extra args.
    for arg in "${EXTRA_CMAKE_ARGS[@]}"; do
        if [[ "${arg}" == -DSPINE_MLIR_LLVM_DIR=* ]]; then
            SPINE_MLIR_LLVM_DIR="${arg#*=}"
        fi
    done
fi
if [[ ${WITH_SPINE_MLIR} -eq 1 && -z "${SPINE_MLIR_LLVM_DIR:-}" ]]; then
    echo "--with-spine-mlir needs the prebuilt LLVM/MLIR toolchain: set the" >&2
    echo "SPINE_MLIR_LLVM_DIR environment variable or pass -DSPINE_MLIR_LLVM_DIR=<dir>." >&2
    exit 1
fi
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
if [[ ${WITH_SPINE_MLIR} -eq 1 ]]; then
    CMAKE_ARGS+=("-DSPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON")
fi
cmake -S "${EP_ROOT}" -B "${BUILD_DIR}" "${CMAKE_ARGS[@]}" "${EP_EXTRA_CMAKE_ARGS[@]}" "${EXTRA_CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN)}"
cmake --install "${BUILD_DIR}" --config "${BUILD_TYPE}"

# The spine-mlir subproject installs its MLIR text tools into the top-level
# bin/ (its install rules live in the submodule and are not parameterizable
# from here). The EP layout keeps that bin/ for EP-owned tools only, so move
# the three MLIR-host tools (spine-graph-opt, mlir-translate, llc — the ones
# ResolveMlirTool resolves; the submodule's opt tool is not built) into
# tools/spine_mlir/bin after the install step. The move only runs for an
# MLIR-enabled host build, so a non-MLIR install tree never carries an empty
# tools/spine_mlir/bin directory.
if [[ ${WITH_SPINE_MLIR} -eq 1 ]]; then
    INSTALL_PREFIX="${SPACEMIT_EP_INSTALL_DIR:-${BUILD_DIR}/installed}"
    MLIR_TOOL_DIR="${INSTALL_PREFIX}/tools/spine_mlir/bin"
    mkdir -p "${MLIR_TOOL_DIR}"
    for tool in spine-graph-opt mlir-translate llc; do
        if [[ -f "${INSTALL_PREFIX}/bin/${tool}" ]]; then
            mv -f "${INSTALL_PREFIX}/bin/${tool}" "${MLIR_TOOL_DIR}/${tool}"
        fi
    done
fi
