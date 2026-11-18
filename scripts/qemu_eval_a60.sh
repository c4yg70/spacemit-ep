#!/bin/bash

QEMU_CMD=("${RISCV_QEMU_ROOT_PATH}/bin/qemu-riscv64" -L "${RISCV_ROOT_PATH}/sysroot" -cpu "max,vlen=256,elen=64,vext_spec=v1.0")
echo "TEST ARCH: A60"
export SPERT_BACKEND="spacemit-k1"

"${QEMU_CMD[@]}" "$@"
