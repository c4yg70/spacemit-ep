#!/usr/bin/env bash
set -euo pipefail

# Keep compiler detection, Autotools probes and links out of object statistics.
if [[ "$*" == *CMakeFiles/cmTC_*.dir/* || "$*" == *conftest.* || " $* " != *" -c "* ]]; then
    exec "$@"
fi

# The native SDK runs two independent Ninja builds in addition to its own.
# Keep all three under one archive, with a combined limit of 768 MiB.
case "$PWD" in
    */ccpkg-riscv64/runtime-build) scope=glibc-core ;;
    */ccpkg-riscv64-ohos/runtime-build) scope=musl-core ;;
    *) scope=sdk ;;
esac
export CCACHE_DIR="$RUNNER_TEMP/ep-ccache/$scope"
if [[ "$scope" != sdk ]]; then
    export CCACHE_MAXSIZE=128Mi
elif [[ "$PLATFORM" == x86_64 ]]; then
    export CCACHE_MAXSIZE=512Mi
else
    export CCACHE_MAXSIZE=768Mi
fi

# Group by the Ninja object target, including CINN sources outside cinn/.
if [[ "$*" == *CMakeFiles/paddle_cinn.dir/* ]]; then
    scope=cinn
elif [[ "$PWD" == */isl-prefix/src/isl-build* ]]; then
    scope=isl
fi
export CCACHE_STATSLOG="$RUNNER_TEMP/ep-ccache-$scope.log"
exec ccache "$@"
