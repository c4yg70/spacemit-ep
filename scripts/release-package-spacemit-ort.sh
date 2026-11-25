#!/bin/bash
set -euo pipefail

# bash release-package-spacemit-ort.sh <platform> [build_type]
EP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARC_PLATFORM=${1:?Usage: $0 <riscv64|x86_64|riscv64.clang|riscv64.ohos> [build_type]}
BUILD_TYPE=${2:-Release}
TOOLCHAIN_NAME=""
case "${ARC_PLATFORM}" in
    riscv64) EP_BUILD_ARCH=rv64; TOOLCHAIN_NAME=linux_riscv64.toolchain.cmake ;;
    riscv64.clang) EP_BUILD_ARCH=rv64-clang; TOOLCHAIN_NAME=linux_riscv64.clang.toolchain.cmake ;;
    riscv64.ohos) EP_BUILD_ARCH=rv64-ohos; TOOLCHAIN_NAME=oh_riscv64.toolchain.cmake ;;
    x86_64) EP_BUILD_ARCH=x86_64 ;;
    *) echo "Unknown platform: ${ARC_PLATFORM}" >&2; exit 1 ;;
esac
BUILD_DIR="${SPACEMIT_EP_BUILD_ROOT:-${EP_ROOT}/build}/${EP_BUILD_ARCH}/${BUILD_TYPE}"
ORT_INSTALL_DIR="${ONNXRUNTIME_INSTALL_DIR:-}"
if [[ -z "${ORT_INSTALL_DIR}" && -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    ORT_INSTALL_DIR="$(sed -n 's/^ONNXRUNTIME_INSTALL_DIR:[^=]*=//p' "${BUILD_DIR}/CMakeCache.txt" | tail -n 1)"
fi
if [[ -z "${ORT_INSTALL_DIR}" ]]; then
    echo "Set ONNXRUNTIME_INSTALL_DIR or build with scripts/build.sh first so CMakeCache.txt records the SDK." >&2
    exit 1
fi
EP_INSTALL_DIR="${SPACEMIT_EP_INSTALL_DIR:-${BUILD_DIR}/installed}"
if [[ ! -d "${ORT_INSTALL_DIR}/include" || ! -d "${EP_INSTALL_DIR}/include" ]]; then
    echo "Both ONNXRUNTIME_INSTALL_DIR and SPACEMIT_EP_INSTALL_DIR must contain installed SDKs." >&2
    exit 1
fi
ORT_INSTALL_DIR="$(cd "${ORT_INSTALL_DIR}" && pwd)"
EP_INSTALL_DIR="$(cd "${EP_INSTALL_DIR}" && pwd)"
ORT_INCLUDE_DIR="${ORT_INSTALL_DIR}/include"
if [[ ! -f "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h" ]]; then
    ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR}/onnxruntime"
fi
if [[ ! -f "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h" ]]; then
    echo "ONNXRUNTIME_INSTALL_DIR must contain the public ORT headers." >&2
    exit 1
fi
VERSION_NUMBER=$(tr -d '[:space:]' < "${EP_ROOT}/VERSION_NUMBER")
PACKAGE_NAME="spacemit-ort.${ARC_PLATFORM}.${VERSION_NUMBER}"
RELEASE_ROOT="${SPACEMIT_EP_RELEASE_ROOT:-${EP_ROOT}/release}"
mkdir -p "${RELEASE_ROOT}"
RELEASE_ROOT="$(cd "${RELEASE_ROOT}" && pwd)"
PKG_DIR="${RELEASE_ROOT}/${PACKAGE_NAME}"
GIT_COMMIT_ID=$(git -C "${EP_ROOT}" rev-parse HEAD)
STRIP_CMD="${STRIP:-strip}"
if [[ -z "${STRIP:-}" && "${ARC_PLATFORM}" != x86_64 && "$(uname -m)" != riscv64 ]]; then
    : "${RISCV_ROOT_PATH:?set RISCV_ROOT_PATH to the target toolchain root}"
    if [[ "${ARC_PLATFORM}" == riscv64 ]]; then
        STRIP_CMD="${RISCV_ROOT_PATH}/bin/riscv64-unknown-linux-gnu-strip"
    else
        STRIP_CMD="${RISCV_ROOT_PATH}/bin/llvm-strip"
    fi
fi
command -v "${STRIP_CMD}" > /dev/null
rm -rf "${PKG_DIR}"
mkdir -p "${PKG_DIR}"/{bin,doc,include,lib,plugin,python,scripts,samples,tools/onnx_test_runner}
cp "${EP_ROOT}/VERSION_NUMBER" "${EP_ROOT}/LICENSE" "${PKG_DIR}/"
cp "${EP_ROOT}/doc/Release_README.md" "${PKG_DIR}/README.md"
cat > "${PKG_DIR}/manifest.json" <<MANIFEST
{
    "manifest_version": 3,
    "name": "spacemit-ort",
    "version": "${VERSION_NUMBER}",
    "description": "SpacemiT ORT ${ARC_PLATFORM} release package",
    "arch": "${ARC_PLATFORM}",
    "package": "${PACKAGE_NAME}",
    "git_commit_id": "${GIT_COMMIT_ID}"
}
MANIFEST

cp -a "${EP_INSTALL_DIR}/include/." "${PKG_DIR}/include/"
# Use one include root, preserving .inc files and provider subdirectories.
cp -a "${ORT_INCLUDE_DIR}/." "${PKG_DIR}/include/"
cp -d "${EP_INSTALL_DIR}"/lib/libonnxruntime_ep_spacemit.so* "${PKG_DIR}/lib/"
cp -d "${ORT_INSTALL_DIR}"/lib/libonnxruntime*.so* "${PKG_DIR}/lib/"
cp -r "${EP_ROOT}/samples/." "${PKG_DIR}/samples/"
mv "${PKG_DIR}/samples/CMakeLists.txt" "${PKG_DIR}/"
cp "${EP_ROOT}/doc/samples/"{README.md,README_CN.md} "${PKG_DIR}/samples/"
cp "${EP_ROOT}/doc/plugin/"{README.md,PLUGIN.md} "${PKG_DIR}/samples/plugin/"
if [[ -d "${EP_INSTALL_DIR}/samples" ]]; then
    cp -r "${EP_INSTALL_DIR}/samples/." "${PKG_DIR}/samples/"
fi
if [[ -d "${EP_INSTALL_DIR}/plugin" ]]; then
    cp -r "${EP_INSTALL_DIR}/plugin/." "${PKG_DIR}/plugin/"
fi
cp "${EP_ROOT}/doc/plugin/README.md" "${EP_ROOT}/samples/plugin/"demo_*.py "${PKG_DIR}/plugin/"
cp "${EP_ROOT}/scripts/"build_samples*.sh "${EP_ROOT}/scripts/build_plugin.sh" \
    "${EP_ROOT}/scripts/run_plugin_demo.sh" "${PKG_DIR}/scripts/"
cp "${EP_ROOT}/doc/tools/onnx_test_runner/README.md" \
    "${EP_ROOT}/tools/onnx_test_runner/create_onnx_test_runner_cases.py" \
    "${PKG_DIR}/tools/onnx_test_runner/"
if [[ -n "${TOOLCHAIN_NAME}" ]]; then
    cp "${EP_ROOT}/cmake/${TOOLCHAIN_NAME}" "${PKG_DIR}/scripts/"
fi
if [[ -d "${EP_INSTALL_DIR}/python" ]]; then
    find "${EP_INSTALL_DIR}/python" -type f \( -name 'onnxruntime_ep_spacemit*.whl' -o -name 'spacemit_epc*.whl' \) -exec cp {} "${PKG_DIR}/python/" \;
fi
cp "${EP_INSTALL_DIR}/bin/onnxruntime_ep_demo" \
    "${EP_INSTALL_DIR}/bin/onnx_test_runner" "${PKG_DIR}/bin/"
# Public ORT SDK distributions need not ship their test utilities.
if [[ -f "${ORT_INSTALL_DIR}/bin/onnxruntime_perf_test" ]]; then
    cp "${ORT_INSTALL_DIR}/bin/onnxruntime_perf_test" "${PKG_DIR}/bin/"
else
    echo "SDK does not include optional tool: onnxruntime_perf_test"
fi
# The core is required by the plugin even when the standalone runtime is disabled.
cp -d "${EP_INSTALL_DIR}"/lib/libspacemit_core.so* "${PKG_DIR}/lib/"
if [[ -d "${EP_INSTALL_DIR}/ccpkg" ]]; then
    cp -a "${EP_INSTALL_DIR}/ccpkg" "${PKG_DIR}/"
    cp "${EP_INSTALL_DIR}/cc_env.sh" "${PKG_DIR}/"
fi
if [[ -f "${EP_INSTALL_DIR}/lib/libspacemit_epc_runtime.so" ]]; then
    cp -d "${EP_INSTALL_DIR}"/lib/libspacemit_epc_runtime.so* "${PKG_DIR}/lib/"
    if [[ -d "${EP_INSTALL_DIR}/ccpkg" ]]; then
        cp "${EP_INSTALL_DIR}/bin/epc_cli" "${PKG_DIR}/bin/"
    fi
fi

while IFS= read -r -d '' binary; do
    "${STRIP_CMD}" "${binary}"
done < <(find "${PKG_DIR}/bin" "${PKG_DIR}/lib" -type f -print0)
tar -C "${RELEASE_ROOT}" -zcf "${RELEASE_ROOT}/${PACKAGE_NAME}.tar.gz" "${PACKAGE_NAME}"
(
    cd "${RELEASE_ROOT}"
    sha256sum "${PACKAGE_NAME}.tar.gz" > "${PACKAGE_NAME}.tar.gz.sha256"
)
echo "Package: ${RELEASE_ROOT}/${PACKAGE_NAME}.tar.gz"
