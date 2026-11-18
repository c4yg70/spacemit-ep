// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/spine_compiled_memory.h"
#include "backend/tile_compiler/spine_tile_compiler_executor_options.h"
#include "framework/spine_graph_executor.h"

namespace spacemit::epc {
class SpineEpcSink;
}

namespace spacemit::backend {

class SpineTileCompilerSession;
class SpineTileCompilerRuntime;
inline constexpr int64_t kMaxGroupProfileTiles = 64;

class SpineTileCompilerGraphExecutor final : public framework::SpineGraphExecutor {
  public:
    SpineTileCompilerGraphExecutor(std::unique_ptr<framework::SpineGraph>,
                                   const framework::SpineExecutorOptions &,
                                   const SpineTileCompilerExecutorOptions & = {});
    ~SpineTileCompilerGraphExecutor() override;
    void         Compile() override;
    absl::Status Predict() override;

    const SpineTileCompilerExecutorOptions * GetCompileOptions() const { return &compile_options_; }

    void * AllocateData(size_t size, core::SpineMemoryType type = core::SpineMemoryType::Default) {
        return memory_.AllocateData(size, type);
    }

    void ReleaseData(void * data, core::SpineMemoryType type = core::SpineMemoryType::Default) {
        memory_.ReleaseData(data, type);
    }

    void * AllocateDataWithId(int64_t id, int64_t size, int64_t type) {
        return memory_.AllocateDataWithId(id, size, type);
    }

    void ProfileGroup(int64_t group_id, int64_t tid, bool begin);
    void DumpTensorData(int64_t group_id, const std::string & name, const void * data, int64_t numel, int64_t width);

  private:
    void                                                    CompileProgram();
    void                                                    InferShape();
    SpineTileCompilerExecutorOptions                        compile_options_;
    SpineCompiledMemory                                     memory_;
    std::unique_ptr<SpineTileCompilerSession>               session_;
    std::unique_ptr<SpineTileCompilerRuntime>               runtime_;
    std::vector<int64_t>                                    input_signature_;
    std::array<core::SpineTimePoint, kMaxGroupProfileTiles> group_profile_starts_{};
    bool                                                    failed_{ false };
};
}  // namespace spacemit::backend
