// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/tile_compiler/spine_tile_compiler_graph_executor.h"
#include "backend/tile_compiler/spine_tile_compiler_runtime.h"
#include "optimizer/spine_graph_transformer.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace spacemit::backend {
using core::SpineDims;
using framework::SpineGraph;

namespace {
::spacemit::core::SpineDims ShapeKey(const std::vector<SpineTileCompilerSession::Binding> & inputs) {
    std::vector<int64_t> key;
    for (const auto & input : inputs) {
        SPINE_EXPECT(input.tensor != nullptr, "TileCompiler input {0} is not bound", input.name);
        const auto & info = input.tensor->Info();
        key.push_back(core::DTypeKey(info.dtype));
        key.push_back(static_cast<int64_t>(info.shape.size()));
        key.insert(key.end(), info.shape.begin(), info.shape.end());
    }
    return key;
}
}  // namespace

SpineTileCompilerGraphExecutor::SpineTileCompilerGraphExecutor(
    std::unique_ptr<framework::SpineGraph>   graph,
    const framework::SpineExecutorOptions &  options,
    const SpineTileCompilerExecutorOptions & compile_options) :
    framework::SpineGraphExecutor(std::move(graph), options),
    compile_options_(compile_options),
    memory_(options) {}

SpineTileCompilerGraphExecutor::~SpineTileCompilerGraphExecutor() = default;

void SpineTileCompilerGraphExecutor::CompileProgram() {
    optimizer::SpineGraphTransformer::NormalizeLogSigmoid(*subgraph_);
    optimizer::SpineGraphTransformer::DecomposeDynamicQuantizeLSTM(*subgraph_);
    optimizer::SpineGraphTransformer::FoldShapeOpConstantAttrs(*subgraph_);
    optimizer::SpineGraphTransformer::EliminateEmptyConcatInputs(*subgraph_);
    session_            = std::make_unique<SpineTileCompilerSession>();
    session_->region_id = options_.model_hash;
    session_->imported  = cinn::tile_compiler::SpineGraphImporter::Import(*subgraph_);
    cinn::tile_compiler::RunPassesFrontendCommon(
        session_->imported, cinn::tile_compiler::TileFrontendOptions(compile_options_.dense_accuracy_level));
    for (size_t i = 0; i < session_->imported.inputs.size(); ++i) {
        const auto & name = session_->imported.input_names.at(i);
        session_->runtime_inputs.push_back({ name, &Input(name) });
    }
    for (size_t i = 0; i < session_->imported.tensor_data.Initializers().size(); ++i) {
        const auto value = session_->imported.tensor_data.Initializers()[i];
        const auto type  = value.type().dyn_cast<::pir::DenseTensorType>();
        SPINE_EXPECT(type, "TileCompiler initializer has no dense type");
        const auto * payload = session_->imported.tensor_data.Find(value);
        SPINE_EXPECT(payload, "TileCompiler initializer has no immutable payload");
        auto tensor = std::make_shared<framework::SpineGraphIOTensor>(
            framework::SpineTensorInfo(cinn::tile_compiler::PirTypeToDType(type.dtype()),
                                       ::common::vectorize<int64_t>(type.dims())),
            const_cast<uint8_t *>(payload->data()));
        SPINE_EXPECT(tensor->Info().GetMemSize() == static_cast<int64_t>(payload->size()),
                     "TileCompiler constant payload mismatch");
        const auto & name = session_->imported.tensor_data.SourceName(value);
        session_->initializers.push_back({ name, tensor.get() });
        session_->folded_initializers.push_back(std::move(tensor));
    }
    for (const auto & name : session_->imported.output_names) {
        session_->runtime_outputs.push_back({ name, &Output(name) });
    }
}

void SpineTileCompilerGraphExecutor::Compile() {
    SPINE_EXPECT(!failed_, "TileCompiler executor cannot reuse a failed compilation");
    try {
        if (compile_options_.epc_compile_only) {
            for (const auto & binding : GetRuntimeInputs()) {
                const auto & name   = ordered_inputs_[binding.index];
                auto *       tensor = subgraph_->GetSpineTensor(name);
                SPINE_EXPECT(tensor->HasKnownRank() && !tensor->Dim().empty(),
                             "EPC input {} requires a known positive rank", name);
                binding.tensor->Reset(framework::SpineTensorInfo(tensor->Type(), tensor->Dim()));
            }
        }
        if (!session_) {
            CompileProgram();
        }
        const auto key = InputSignature();
        if (runtime_) {
            SPINE_EXPECT(key == input_signature_, "TileCompiler shape change is not supported after dispatch");
            return;
        }
        InferShape();
        auto runtime = std::make_unique<SpineTileCompilerRuntime>(*this, *session_);
        runtime->Initialize();
        if (!compile_options_.epc_compile_only) {
            runtime->Prepare();
        }
        runtime_         = std::move(runtime);
        input_signature_ = key;
        MaybeDumpSubgraph();
    } catch (const std::exception & error) {
        failed_ = true;
        SPINE_THROW_EX("TileCompiler compilation failed for graph {}: {}", GetGraphName(), error.what());
    } catch (...) {
        failed_ = true;
        throw;
    }
}

absl::Status SpineTileCompilerGraphExecutor::Predict() {
    SPINE_EXPECT(runtime_ && !failed_ && !compile_options_.epc_compile_only, "TileCompiler forward is not ready");
    spert::Stream stream(GetBackendHandle(), static_cast<uint32_t>(GetThreadNum()));
    const auto    start =
        options_.profile ? options_.profile->StartPoint(options_.profile_thread_offset) : core::GetTimeNow();
    auto future = runtime_->Launch(&stream, static_cast<uint32_t>(GetThreadNum()));
    SPINE_EXPECT(!future.valid() || future.sync() == spert::Status::Ok, "TileCompiler launch failed");
    if (options_.profile) {
        options_.profile->EndPoint(core::SpineEventCategory::SESSION_EVENT, GetGraphName(), start, {},
                                   options_.profile_thread_offset);
    }
    return absl::OkStatus();
}

void SpineTileCompilerGraphExecutor::InferShape() {
    SPINE_EXPECT(session_ && session_->imported.program, "TileCompiler session is not initialized");
    auto shape_key = ShapeKey(session_->runtime_inputs);
    if (session_->dispatched && shape_key != session_->dispatched_shape_key) {
        SPINE_THROW_EX("SpineTileCompiler shape change is not supported after dispatch");
    }

    auto * context = session_->imported.program->module_op().ir_context();
    SPINE_EXPECT(session_->runtime_inputs.size() == session_->imported.inputs.size(),
                 "TileCompiler input value count mismatch");
    for (size_t i = 0; i < session_->runtime_inputs.size(); ++i) {
        auto &       input     = session_->runtime_inputs[i];
        const auto & info      = input.tensor->Info();
        const auto   elem_type = cinn::tile_compiler::DTypeToPirType(info.dtype, context);
        session_->imported.inputs[i].set_type(
            ::pir::DenseTensorType::get(context, elem_type, ::common::make_ddim(info.shape)));
    }
    cinn::tile_compiler::RunPassesInferShape(session_->imported, cinn::tile_compiler::ShapePhase::kBound);

    SPINE_EXPECT(session_->runtime_outputs.size() == session_->imported.outputs.size(),
                 "TileCompiler output binding mismatch");
    for (size_t i = 0; i < session_->runtime_outputs.size(); ++i) {
        const auto type = session_->imported.outputs[i].type().dyn_cast<::pir::DenseTensorType>();
        SPINE_EXPECT(type, "TileCompiler requires dense output types");
        SPINE_EXPECT(type.dims().size() >= 0, "TileCompiler output rank is unresolved");
        core::SpineDims shape = ::common::vectorize<int64_t>(type.dims());
        for (auto dim : shape) {
            SPINE_EXPECT(dim >= 0, "TileCompiler output still has dynamic dimensions");
        }
        auto * tensor = session_->runtime_outputs[i].tensor;
        tensor->Reset(framework::SpineTensorInfo(cinn::tile_compiler::PirTypeToDType(type.dtype()), shape));
    }
    session_->inferred_shape_key = std::move(shape_key);
    session_->shape_inferred     = true;
}

void SpineTileCompilerGraphExecutor::ProfileGroup(int64_t group_id, int64_t tid, bool is_begin) {
    if (options_.profile == nullptr) {
        return;
    }
    if (tid < 0 || tid >= kMaxGroupProfileTiles) {
        return;
    }
    // Every tile stamps its own span: begin/end alternate per tile, and the
    // per-tid slots are written by that tile's worker thread only — no locking.
    if (is_begin) {
        group_profile_starts_[static_cast<size_t>(tid)] =
            options_.profile->StartPoint(options_.profile_thread_offset + tid);
        return;
    }
    options_.profile->EndPoint(::spacemit::core::SpineEventCategory::KERNEL_EVENT,
                               "tile_group_" + std::to_string(group_id),
                               group_profile_starts_[static_cast<size_t>(tid)], {},
                               options_.profile_thread_offset + static_cast<ptrdiff_t>(tid));
}

void SpineTileCompilerGraphExecutor::DumpTensorData(int64_t             group_id,
                                                    const std::string & name,
                                                    const void *        data,
                                                    int64_t             numel,
                                                    int64_t             elem_bytes) {
    if (data == nullptr || numel <= 0 || elem_bytes <= 0) {
        return;
    }
    const auto prefix = options_.dump_tensors_prefix.empty() ? std::string(".") : options_.dump_tensors_prefix;
    std::filesystem::create_directories(prefix);
    const auto    file_name = fmt::format("tile_group_{}_{}.bin", group_id, ::spacemit::utils::SanitizeFileName(name));
    const auto    path      = (std::filesystem::path(prefix) / file_name).string();
    std::ofstream dump(path, std::ios::binary | std::ios::out);
    if (!dump.is_open()) {
        // The dump exists to debug numerics; a silently missing file sends the
        // investigation down a wrong path. Warn loudly instead.
        SPINE_WARN_EX("group dump failed to open {} (group {}, tensor {})", path, group_id, name);
        return;
    }
    dump.write(static_cast<const char *>(data), static_cast<std::streamsize>(numel * elem_bytes));
    dump.flush();
    if (!dump.good()) {
        SPINE_WARN_EX("group dump {} (group {}, tensor {}) may be incomplete: {} of {} bytes written", path, group_id,
                      name, static_cast<int64_t>(dump.tellp()), numel * elem_bytes);
    }
}

}  // namespace spacemit::backend

extern "C" void spine_profile_group(int64_t handle, int64_t group, int64_t tid, int64_t begin) {
    if (!handle) {
        return;
    }
    try {
        reinterpret_cast<spacemit::backend::SpineTileCompilerRuntime *>(handle)->Executor().ProfileGroup(group, tid,
                                                                                                         begin != 0);
    } catch (...) {
    }
}

extern "C" void spine_dump_tensor(int64_t      handle,
                                  int64_t      group,
                                  const char * name,
                                  const void * data,
                                  int64_t      numel,
                                  int64_t      width) {
    if (!handle || !name) {
        return;
    }
    try {
        reinterpret_cast<spacemit::backend::SpineTileCompilerRuntime *>(handle)->Executor().DumpTensorData(
            group, name, data, numel, width);
    } catch (...) {
    }
}
