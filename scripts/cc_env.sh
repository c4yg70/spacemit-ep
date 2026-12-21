#!/bin/bash
# Initialize the environment for TileCompiler (CINN) JIT compilation.
#
# Generated code uses kernel headers and spacemit_core from the kit.
# The compiler must also find the external SpeRT headers and -lspert.
#
# Usage: source cc_env.sh

# Resolve this script's directory so the kit is relocatable.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"

export SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR="${SCRIPT_DIR}/ccpkg"
