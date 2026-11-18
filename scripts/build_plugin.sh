#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
# Build the custom-op sample against a packaged SpacemiT EP SDK.
# Usage: bash build_plugin.sh [release_root] [build_dir] [extra_cmake_args...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${1:-${SCRIPT_DIR}/..}" && pwd)"
BUILD_DIR="${2:-${RELEASE_ROOT}/build_plugin}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
mkdir -p "${BUILD_DIR}"
BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"
PLUGIN_SRC_DIR="${RELEASE_ROOT}/plugin"
if [[ ! -f "${PLUGIN_SRC_DIR}/CMakeLists.txt" ]]; then
    echo "Plugin source dir not found: ${PLUGIN_SRC_DIR}" >&2
    exit 1
fi
CMAKE_ARGS=()
TOOLCHAIN_FILE="${CMAKE_TOOLCHAIN_FILE:-}"
if [[ -z "${TOOLCHAIN_FILE}" ]]; then
    for candidate in "${RELEASE_ROOT}/scripts/"*.toolchain.cmake; do
        if [[ -f "${candidate}" ]]; then
            TOOLCHAIN_FILE="${candidate}"
            break
        fi
    done
fi
if [[ -n "${TOOLCHAIN_FILE}" ]]; then
    CMAKE_ARGS+=("-DCMAKE_TOOLCHAIN_FILE=${TOOLCHAIN_FILE}")
fi
cmake -S "${PLUGIN_SRC_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
    -DSPACEMIT_EP_INSTALL_DIR="${RELEASE_ROOT}" "${CMAKE_ARGS[@]}" "$@"
cmake --build "${BUILD_DIR}" --config Release --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN)}"
echo "Built: ${BUILD_DIR}/libcustom_plugin.so"
