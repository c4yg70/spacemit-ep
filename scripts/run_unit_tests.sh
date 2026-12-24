#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Execute packaged SpacemiT-EP C++ unit tests directly from an extracted build
# artifact bundle (no source checkout, CMake, or E2E models required).
#
# Usage:
#   bash scripts/run_unit_tests.sh [--verify-k3] <bundle_dir> <fast|full> [result_dir]

set -euo pipefail

VERIFY_K3=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify-k3)
            VERIFY_K3=1
            shift
            ;;
        -h | --help)
            echo "Usage: $0 [--verify-k3] <bundle_dir> <fast|full> [result_dir]"
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "ERROR: unknown option: $1" >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 [--verify-k3] <bundle_dir> <fast|full> [result_dir]" >&2
    exit 2
fi

BUNDLE_DIR="$(cd "$1" && pwd -P)"
TIER="$2"
RESULT_DIR="${3:-$PWD/unit-test-results}"

case "$TIER" in
    fast | full) ;;
    *)
        echo "ERROR: unsupported test tier: $TIER (expected fast or full)" >&2
        exit 2
        ;;
esac

if [[ $VERIFY_K3 -eq 1 ]]; then
    echo "=== [1] Verify SpacemiT K3 Hardware Identity ==="
    arch="$(uname -m)"
    echo "Architecture: $arch"
    if [[ "$arch" != "riscv64" ]]; then
        echo "ERROR: expected riscv64 host, got $arch" >&2
        exit 1
    fi
    if [[ ! -r /proc/device-tree/compatible ]]; then
        echo "ERROR: /proc/device-tree/compatible is missing or unreadable" >&2
        exit 1
    fi
    compatible="$(tr '\0' '\n' < /proc/device-tree/compatible)"
    if ! grep -Eq '^spacemit,k3(-|$)' <<< "$compatible" ||
        grep -Eq '^spacemit,k1(-|$)' <<< "$compatible"; then
        echo "ERROR: expected a SpacemiT K3 device tree" >&2
        exit 1
    fi
    echo "SpacemiT K3 detected (nproc=$(nproc))"
fi

echo "=== Verify Packaged Binary & Library SHA-256 ==="
if [[ -f "$BUNDLE_DIR/manifest.txt" ]]; then
    cat "$BUNDLE_DIR/manifest.txt"
fi
(cd "$BUNDLE_DIR" && sha256sum --check SHA256SUMS.txt)

export LD_LIBRARY_PATH="$BUNDLE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

TEST_BINARIES=(
    spacemit_ep_test_framework
    spacemit_ep_test_optimizer
    spacemit_ep_test_backend_default
    spacemit_ep_test_contrib_ops
    spacemit_ep_test_spine_kernel_ext
)

echo "=== Verify Runtime Shared Library Resolution ==="
for probe_bin in "${TEST_BINARIES[@]}"; do
    bin_path="$BUNDLE_DIR/bin/$probe_bin"
    if [[ ! -x "$bin_path" ]]; then
        echo "ERROR: missing executable in bundle: $bin_path" >&2
        exit 1
    fi
    ldd_out="$(ldd "$bin_path")"
    echo "--- ldd $probe_bin ---"
    if grep -Fq '=> not found' <<< "$ldd_out"; then
        echo "$ldd_out" >&2
        echo "ERROR: $probe_bin has unresolved shared library dependencies" >&2
        exit 1
    fi
    matched_libs="$(grep -E 'libspacemit_core\.so|libonnxruntime\.so|libspert\.so' <<< "$ldd_out" || true)"
    if [[ -n "$matched_libs" ]]; then
        echo "$matched_libs"
        while IFS= read -r line; do
            [[ -z "$line" ]] && continue
            if [[ "$line" != *"=> $BUNDLE_DIR/lib/"* ]]; then
                echo "ERROR: $probe_bin resolved shared library outside bundle: $line" >&2
                exit 1
            fi
        done <<< "$matched_libs"
    fi
done

mkdir -p "$RESULT_DIR/fast"
if [[ "$TIER" == "full" ]]; then
    mkdir -p "$RESULT_DIR/extended"
fi

SUMMARY_ROWS=()
FAILURES=0

now_ms() {
    python3 -c 'import time; print(int(time.monotonic() * 1000))'
}

run_suite() {
    local suite_tier="$1"
    local label="$2"
    local bin_name="$3"
    local filter="$4"
    local json_name="$5"
    local json_path="$RESULT_DIR/$suite_tier/$json_name"

    echo ""
    echo "--- Running $label ($bin_name --gtest_filter='$filter') ---"
    rm -f "$json_path"
    local t0 t1 elapsed_ms rc
    t0="$(now_ms)"
    set +e
    "$BUNDLE_DIR/bin/$bin_name" --gtest_filter="$filter" --gtest_output="json:$json_path"
    rc=$?
    set -e
    t1="$(now_ms)"
    elapsed_ms=$((t1 - t0))

    local status="PASS"
    if [[ $rc -ne 0 ]]; then
        status="FAIL (exit=$rc)"
        FAILURES=$((FAILURES + 1))
    elif [[ ! -s "$json_path" ]]; then
        status="FAIL (missing JSON)"
        FAILURES=$((FAILURES + 1))
    fi
    echo "RESULT $label status=$status elapsed_ms=$elapsed_ms"
    SUMMARY_ROWS+=("| \`$label\` | $suite_tier | $status | ${elapsed_ms} ms |")
}

echo ""
echo "=== Running Fast Tier Unit Tests ==="
run_suite fast "framework.spacemit_ep" spacemit_ep_test_framework "*" "framework.json"
run_suite fast "optimizer.spacemit_ep" spacemit_ep_test_optimizer "*" "optimizer.json"
run_suite fast "backend.default.fast" spacemit_ep_test_backend_default "-Full/*:*_Full" "backend_default.json"
run_suite fast "contrib_ops.fast" spacemit_ep_test_contrib_ops "-Full/*:*_Full" "contrib_ops.json"
run_suite fast "spine_kernel_ext.fast" spacemit_ep_test_spine_kernel_ext "-Full/*:*_Full" "spine_kernel_ext.json"

echo ""
echo "=== Validating Fast Tier GTest JSON Results ==="
if ! python3 "$BUNDLE_DIR/scripts/check_gtest_results.py" "$RESULT_DIR/fast"; then
    FAILURES=$((FAILURES + 1))
fi

if [[ "$TIER" == "full" ]]; then
    echo ""
    echo "=== Running Extended Tier Unit Tests ==="
    run_suite extended "backend.default.extended" spacemit_ep_test_backend_default "Full/*:*_Full" "backend_default.json"
    run_suite extended "contrib_ops.extended" spacemit_ep_test_contrib_ops "Full/*:*_Full" "contrib_ops.json"
    run_suite extended "spine_kernel_ext.extended" spacemit_ep_test_spine_kernel_ext "Full/*:*_Full" "spine_kernel_ext.json"

    echo ""
    echo "=== Validating Extended Tier GTest JSON Results ==="
    if ! python3 "$BUNDLE_DIR/scripts/check_gtest_results.py" "$RESULT_DIR/extended"; then
        FAILURES=$((FAILURES + 1))
    fi
fi

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
        echo "### Unit Test Summary (\`$(uname -m)\`, tier=\`$TIER\`, backend=\`${SPERT_BACKEND:-auto}\`)"
        echo ""
        echo "| Suite | Tier | Status | Elapsed |"
        echo "| --- | --- | --- | --- |"
        for row in "${SUMMARY_ROWS[@]}"; do
            echo "$row"
        done
        echo ""
    } >> "$GITHUB_STEP_SUMMARY"
fi

echo ""
echo "=== Unit Test Run Finished (failures=$FAILURES) ==="
if [[ $FAILURES -ne 0 ]]; then
    exit 1
fi
