// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Environment table for the tile_compiler suites' own diagnostics.
//
// These variables are test-only: the EP never reads them, and they live here
// instead of in `src/core/env.h` so a production knob and a test switch can
// never be confused. Both default to off, because a dump is a debugging aid
// rather than an assertion, and leaving it on writes one file per stage and per
// fusion group per thread count -- enough to make `ctest` unusable.
//
// Every tile_compiler test target shares this table, so the names and their
// meaning are learned from the descriptions below.

#include <cstdlib>
#include <string>

namespace onnxruntime::spacemit::test_helpers {

struct TileCompilerTestEnvVar {
    const char * name;
    const char * description;
};

// Intermediate IR: PIR at the frontend and lowering stage boundaries, the built
// module IR, and the EmitC source the tile compiler hands to the host compiler.
inline constexpr TileCompilerTestEnvVar kTileCompilerTestDumpIr = {
    "TILE_COMPILER_TEST_DUMP_IR",
    "Dump PIR, lowered IR and EmitC snapshots of each tile-compiler lowering",
};

// Intermediate tensors: the exported source model and every fusion group's DDR
// output, per region and thread count.
inline constexpr TileCompilerTestEnvVar kTileCompilerTestDumpTensors = {
    "TILE_COMPILER_TEST_DUMP_TENSORS",
    "Dump the exported model and the output tensor of every fusion group",
};

// The table of record: every switch the tile_compiler suites read, in one list.
inline constexpr TileCompilerTestEnvVar kTileCompilerTestEnvVars[] = {
    kTileCompilerTestDumpIr,
    kTileCompilerTestDumpTensors,
};

// Unset, empty, or "0" leaves the switch off; any other value turns it on.
inline bool TileCompilerTestEnvEnabled(const TileCompilerTestEnvVar & var) {
    const char * value = std::getenv(var.name);
    return value != nullptr && *value != '\0' && std::string(value) != "0";
}

inline bool TileCompilerTestDumpIr() {
    return TileCompilerTestEnvEnabled(kTileCompilerTestDumpIr);
}

inline bool TileCompilerTestDumpTensors() {
    return TileCompilerTestEnvEnabled(kTileCompilerTestDumpTensors);
}

// Coroutine stack request for tile execution. The runtime clamps the request to
// [4 KiB, 512 KiB] and falls back to 16 KiB when it is unset, which the tile
// bodies exceed; the tests therefore raise the default to 128 KiB. The call
// sites pass overwrite = 0, so an explicit `SPERT_STACK_BYTES` in the
// environment stays authoritative.
inline constexpr const char * kSpertStackBytesEnv         = "SPERT_STACK_BYTES";
inline constexpr const char * kTileCompilerTestStackBytes = "131072";  // 128 KiB

}  // namespace onnxruntime::spacemit::test_helpers
