#!/bin/bash
# Initialize the environment for TileCompiler (CINN) JIT compilation.
#
# The TileCompiler JIT-compiles generated EmitC source at runtime. The generated
# source includes kernel headers (spe_kernel_*.h, spe_kernel_ext.h, spert.hpp)
# and links the unified spacemit_core library. This script points the JIT compiler at the
# installed ccpkg kit, so the tile compiler runs from the install tree without
# the source/build tree.
#
# Usage: source cc_env.sh

# Resolve this script's directory so the kit is relocatable.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"

# One variable covers the whole kit: ccpkg/include holds every header the
# generated source includes, ccpkg/lib/<machine> holds the unified spacemit_core library.
export SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR="${SCRIPT_DIR}/ccpkg"
