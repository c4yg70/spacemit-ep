#!/bin/bash
set -euo pipefail

# Validate arguments.
if [ $# -ne 4 ]; then
    echo "Error: Invalid number of arguments"
    echo "Usage: $0 [A60|A100] [TEST_EP] [TEST_CASE_LIST] [LOG_PREFIX]"
    exit 1
fi

: "${RISCV_ROOT_PATH:?set RISCV_ROOT_PATH to the target toolchain root}"
: "${RISCV_QEMU_ROOT_PATH:?set RISCV_QEMU_ROOT_PATH to the QEMU root}"

case "$1" in
    A60)
        QEMU_CMD=("${RISCV_QEMU_ROOT_PATH}/bin/qemu-riscv64" -L "${RISCV_ROOT_PATH}/sysroot" -cpu "max,vlen=256,elen=64,vext_spec=v1.0")
        echo "TEST ARCH: A60"
        export SPERT_BACKEND="spacemit-k1"
        ;;
    A100)
        QEMU_CMD=("${RISCV_QEMU_ROOT_PATH}/bin/qemu-riscv64" -L "${RISCV_ROOT_PATH}/sysroot" -cpu "max,vlen=1024,elen=64,vext_spec=v1.0")
        echo "TEST ARCH: A100"
        export SPERT_BACKEND="spacemit-k3"
        ;;
    *)
        echo "Error: Invalid argument '$1'"
        echo "Usage: $0 [A60|A100] [TEST_EP] [TEST_CASE_LIST] [LOG_PREFIX]"
        exit 1
        ;;
esac

    # Test list and report prefix.
    TEST_EP="${2}"
    TEST_CASE_LIST="${3}"
    LOG_PREFIX="${4}"

# Require the test list before running any filters.
if [ ! -f "$TEST_CASE_LIST" ]; then
    echo "Error: Test case list file not found: $TEST_CASE_LIST"
    exit 1
fi

# Run every filter and propagate any failure after collecting reports.
FAILED=0
while IFS= read -r TEST_FILTER || [[ -n "${TEST_FILTER}" ]]; do
    # Skip empty lines and comments.
    if [[ -z "$TEST_FILTER" || "$TEST_FILTER" == \#* ]]; then
        continue
    fi

    echo "Running test with filter: $TEST_FILTER"
    if ! "${QEMU_CMD[@]}" "$TEST_EP" --gtest_filter="$TEST_FILTER" --gtest_output="json:${LOG_PREFIX}_${TEST_FILTER}.json"; then
        FAILED=1
        echo "Test failed with filter: $TEST_FILTER"
        # Preserve crash evidence when the executable did not write a report.
        json_file="${LOG_PREFIX}_${TEST_FILTER}.json"
        if [ ! -f "$json_file" ]; then
            cat > "$json_file" <<JSONEOF
{
  "testsuites": [
    {
      "name": "CrashMarker",
      "testsuite": [
        {
          "name": "${TEST_FILTER}",
          "result": "CRASHED",
          "failures": [{"failure": "qemu aborted or core dumped"}]
        }
      ]
    }
  ]
}
JSONEOF
        fi
    fi
done < "$TEST_CASE_LIST"

exit "${FAILED}"
