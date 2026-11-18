// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Additive adapter ABI; independent of the generated kernel/runtime ABI.
#define SPACEMIT_EPC_ABI_VERSION 1

typedef struct SpacemitEpcSession SpacemitEpcSession;

typedef struct SpacemitEpcBuffer {
    void * data;
    size_t bytes;
} SpacemitEpcBuffer;

typedef struct SpacemitEpcTensorInfo {
    const char *    name;
    uint32_t        dtype;  // SpineDType: f16=1, f32=2, i8=3, u8=4, i16=5, i32=6, i64=7, f64=8
    size_t          rank;
    const int64_t * shape;
    size_t          bytes;
} SpacemitEpcTensorInfo;

// Status functions return 0 on success, 1 on failure. No exception crosses this
// interface. A non-null error buffer with positive capacity receives a terminated
// message (possibly truncated). Metadata pointers are borrowed until Destroy.
// Callers must keep handles alive for the entire call and synchronize Destroy
// with ALL other calls. Run rejects simultaneous use of the same session.
uint32_t SpacemitEpcAbiVersion(void);
int      SpacemitEpcCreate(const char *          bundle_dir,
                           const char *          dump_dir,
                           const char *          profile_prefix,
                           SpacemitEpcSession ** session,
                           char *                error,
                           size_t                error_capacity);
void     SpacemitEpcDestroy(SpacemitEpcSession * session);
int      SpacemitEpcGetInfo(const SpacemitEpcSession * session,
                            size_t *                   input_count,
                            size_t *                   output_count,
                            uint32_t *                 grid_size,
                            char *                     error,
                            size_t                     error_capacity);
int      SpacemitEpcGetTensorInfo(const SpacemitEpcSession * session,
                                  int                        is_output,
                                  size_t                     index,
                                  SpacemitEpcTensorInfo *    info,
                                  char *                     error,
                                  size_t                     error_capacity);
// Buffers are in manifest order, compact native-endian bytes of the advertised
// dtype/shape. Caller memory need not be aligned. Run copies into aligned session
// storage and copies completed outputs back before returning. Capacities must
// cover each descriptor; actual pointer validity remains the caller's obligation.
int      SpacemitEpcRun(SpacemitEpcSession *      session,
                        const SpacemitEpcBuffer * inputs,
                        size_t                    input_count,
                        const SpacemitEpcBuffer * outputs,
                        size_t                    output_count,
                        char *                    error,
                        size_t                    error_capacity);

#ifdef __cplusplus
}
#endif
