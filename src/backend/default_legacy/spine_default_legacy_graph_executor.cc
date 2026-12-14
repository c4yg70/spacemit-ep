// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/plugin/spacemit_plugin_bridge.h"
#include "backend/default_legacy/spine_dispatch_overlay_manager.h"
#include "backend/default_legacy/spine_memory_utils.h"
#include "core/env.h"
#include "optimizer/spine_graph_transformer.h"

namespace spacemit::operators {
using core::SpineDims;
using framework::SpineNode;
using framework::SpineTensor;

namespace {
template <class Map, class Key> bool Contains(const Map & map, const Key & key) {
    return map.find(key) != map.end();
}

// Legacy kernels use one physical axis and byte storage. Keep these details
// local to their memory records, including for immutable inputs.
OnnxTensorInfo LegacyStorage(OnnxTensorInfo info) {
    if (info.shape.empty()) {
        info.shape = { 1 };
    }
    if (info.dtype == core::dtype::kBool) {
        info.dtype = core::dtype::kUInt8;
    }
    return info;
}

void RuntimeStageLog(const char * msg) {
    if (std::getenv("SPACEMIT_EP_STAGE_LOG")) {
        std::fprintf(stderr, "[ep-stage] %s\n", msg);
        std::fflush(stderr);
    }
}
}  // namespace

SpineDefaultLegacyGraphExecutor::SpineDefaultLegacyGraphExecutor(
    std::unique_ptr<framework::SpineGraph>    graph,
    const framework::SpineExecutorOptions &   options,
    const SpineDefaultLegacyExecutorOptions & compile_options) :
    framework::SpineGraphExecutor(std::move(graph), options),
    compile_options_(compile_options) {
    spine_compute_contexts_.resize(static_cast<size_t>(GetThreadNum()));
    for (const auto & [name, source] : subgraph_->Initializers()) {
        if (!source.is_constant) {
            continue;
        }
        const auto info     = source.GetTensorInfo();
        auto [it, inserted] = initializer_views_.try_emplace(
            name, LegacyStorage(info), const_cast<char *>(source.RawData().data()), subgraph_->GetSpineTensor(name));
        it->second.SetScalar(info.shape.empty());
        it->second.SetConstant();
    }
}

bool SpineDefaultLegacyGraphExecutor::HasInitializerName(const std::string & name) const {
    return IsInitializerTensor(name);
}

const OnnxTensorData * SpineDefaultLegacyGraphExecutor::GetInitializerData(const std::string & name) const {
    const auto it = initializer_views_.find(name);
    return it == initializer_views_.end() ? nullptr : &it->second;
}

void SpineDefaultLegacyGraphExecutor::BindInitializerData(const std::string & name, const OnnxTensorData & data) {
    initializer_views_.insert_or_assign(name, data);
}

SpineOperator * SpineDefaultLegacyGraphExecutor::GetOperator(const framework::SpineNode & node) const {
    const auto it = operators_by_node_.find(node.Index());
    return it == operators_by_node_.end() ? nullptr : it->second;
}

void SpineDefaultLegacyGraphExecutor::SetOperator(const framework::SpineNode & node, SpineOperator * op) {
    operators_by_node_[node.Index()] = op;
}

void SpineDefaultLegacyGraphExecutor::Compile() {
    SPINE_EXPECT(!failed_, "DefaultLegacy executor cannot reuse a failed compilation");
    try {
        if (!initialized_) {
            optimizer::SpineGraphTransformer::NormalizeLogSigmoid(*subgraph_);
            optimizer::SpineGraphTransformer(compile_options_.disable_float16_epilogue, compile_options_.is_qdq_model,
                                             compile_options_.dense_accuracy_level, compile_options_.disable_passes,
                                             options_.core_arch_info, GetSharedMemSize())
                .Apply(*subgraph_);
            // Only metadata ports affect shape through values. Ordinary
            // activation addresses and payloads must not invalidate dispatch.
            static const std::unordered_set<std::string> shape_ops{ "Reshape", "Squeeze",    "Unsqueeze", "Split",
                                                                    "Slice",   "Resize",     "Pad",       "Expand",
                                                                    "Tile",    "ReduceMean", "ReduceSum", "ReduceMax" };
            for (const auto * node : subgraph_->GetSpineNodes()) {
                if (!shape_ops.count(node->OpType())) {
                    continue;
                }
                for (size_t i = 1; i < node->InputCount(); ++i) {
                    const auto * tensor = node->InputPtr(i);
                    if (tensor && graph_inputs_.count(tensor->Name()) && !IsInitializerTensor(tensor->Name())) {
                        shape_inputs_.insert(tensor->Name());
                    }
                }
            }
        }
        utils::spine_hash_map<std::string, OnnxTensorData> inputs;
        for (const auto & binding : GetRuntimeInputs()) {
            const auto & name  = ordered_inputs_[binding.index];
            const auto & bound = *binding.tensor;
            if (!bound.IsPresent()) {
                continue;
            }
            auto           info = LegacyStorage(bound.Info());
            OnnxTensorData data(info, bound.GetBufferRaw(), subgraph_->GetSpineTensor(name));
            data.SetScalar(bound.Info().shape.empty());
            inputs.emplace(name, data);
            if (initialized_ && Contains(inputs_, name)) {
                SPINE_EXPECT(inputs_.at(name).tensor_info.dtype == info.dtype, "input dtype changed");
                inputs_.at(name).tensor_info = info;
                inputs_.at(name).SetScalar(data.IsScalar());
                inputs_.at(name).SetBufferRaw(data.GetBufferRaw(), data.GetBufferRawSize());
            }
        }
        const auto signature = InputSignature();
        SPINE_EXPECT(!initialized_ || IsDynamic() || signature == input_signature_,
                     "static DefaultLegacy input shape changed");
        CompileInputs(inputs);
        for (const auto & name : ordered_outputs_) {
            auto found = outputs_.find(name);
            SPINE_EXPECT(found != outputs_.end(), "DefaultLegacy output {} is not compiled", name);
            auto info = found->second->tensor_info;
            if (found->second->IsScalar()) {
                info.shape.clear();
            }
            if (info.dtype == core::dtype::kUInt8 && subgraph_->GetSpineTensor(name)->Type() == core::dtype::kBool) {
                info.dtype = core::dtype::kBool;
            }
            Output(name).Reset(info);
        }
        input_signature_ = signature;
        initialized_     = true;
    } catch (const std::exception & error) {
        failed_ = true;
        shape_key_.clear();
        SPINE_THROW_EX("DefaultLegacy compilation failed for graph {}: {}", GetGraphName(), error.what());
    } catch (...) {
        failed_ = true;
        shape_key_.clear();
        throw;
    }
}

absl::Status SpineDefaultLegacyGraphExecutor::Predict() {
    SPINE_EXPECT(initialized_ && !failed_, "DefaultLegacy executor is not ready");
    for (const auto & name : ordered_outputs_) {
        auto & destination = Output(name);
        auto * tensor      = outputs_.at(name);
        // Only a produced, independent output can borrow the caller's storage.
        // A view must retain its input/root buffer until all consumers finish.
        if (!tensor->IsDominated() && !tensor->IsConstant() && !Contains(inputs_, name)) {
            tensor->SetBufferRaw(destination.GetBufferRaw(), destination.GetBufferRawSize());
        }
    }
    auto *        contexts = InitializeComputeContexts();
    spert::Stream stream(GetBackendHandle(), static_cast<uint32_t>(GetThreadNum()));
    const auto    start =
        options_.profile ? options_.profile->StartPoint(options_.profile_thread_offset) : core::GetTimeNow();
    auto future =
        stream.launch(spert::Grid(static_cast<uint32_t>(GetThreadNum())), [this, contexts](spert::Context * ctx) {
            const auto tid     = static_cast<ptrdiff_t>(ctx->program_id(0));
            auto &     context = contexts[tid];
            context.tid        = tid;
            context.spert_ctx  = ctx;
            auto run           = [&](SpineOperator * op) {
                auto *     profile = context.spine_profile;
                const auto lane    = context.tid_offset + tid;
                const auto begin   = profile ? profile->StartPoint(lane) : core::GetTimeNow();
                op->Predict(&context);
                if (profile) {
                    profile->EndPoint(core::SpineEventCategory::NODE_EVENT, op->GetNode()->Name(), begin, {}, lane);
                }
                ctx->sync();
            };
            for (auto index : spine_operators_execution_order_) {
                auto * op = spine_operators_[index].get();
                run(op);
                for (size_t i = 0; i < op->PostPredictOperatorSize(); ++i) {
                    run(op->GetPostPredictOperator(i));
                }
            }
        });
    SPINE_EXPECT(future.valid() && future.sync() == spert::Status::Ok, "DefaultLegacy launch failed");
#ifdef SPACEMIT_EP_BUILD_DUMP_IO_TENSOR
    if (!options_.dump_tensors_prefix.empty()) {
        for (size_t i = 0; i < spine_operators_execution_order_.size(); ++i) {
            auto * op = spine_operators_[spine_operators_execution_order_[i]].get();
            for (size_t j = 0; j < op->OutputTensorCount(); ++j) {
                auto & output = op->GetOutputTensor(j);
                if (!output.tensor) {
                    continue;
                }
                output.SaveToNpy(options_.dump_tensors_prefix, fmt::format("{}_{}_{}.npy", i, op->GetNode()->Name(), j),
                                 fmt::format("{}_{}_{}_packed.npy", i, op->GetNode()->Name(), j));
            }
        }
    }
#endif
    for (const auto & name : ordered_outputs_) {
        auto *     tensor      = outputs_.at(name);
        auto &     destination = Output(name);
        const auto size        = destination.Info().GetMemSize();
        if (size && tensor->GetBufferRaw() != destination.GetBufferRaw()) {
            SPINE_EXPECT(tensor->GetBufferRaw(), "DefaultLegacy output {} has no storage", name);
            spe_memcpy(destination.GetBufferRaw(), tensor->GetBufferRaw(), static_cast<size_t>(size));
        }
    }
    if (options_.profile) {
        options_.profile->EndPoint(core::SpineEventCategory::SESSION_EVENT, GetGraphName(), start, {},
                                   options_.profile_thread_offset);
    }
    return absl::OkStatus();
}

SpineDefaultLegacyGraphExecutor::~SpineDefaultLegacyGraphExecutor() {
    spine_operators_.clear();

    for (auto & valid_intermediate_buffer : valid_intermediate_buffers_) {
        ReleaseData(valid_intermediate_buffer.first);
        valid_intermediate_buffer.first = nullptr;
    }
    valid_intermediate_buffers_.clear();

    ReleaseData(workspace_buffer_);
    workspace_buffer_      = nullptr;
    workspace_buffer_size_ = 0;

    ReleaseTrackedAllocations();
}

bool SpineDefaultLegacyGraphExecutor::IsDynamic() {
    return subgraph_->IsDynamic();
}

void SpineDefaultLegacyGraphExecutor::LaunchKernelDispatch(SpineOperator & operator_impl, spert::Stream & stream) {
    // Legacy packing may use device resources during dispatch initialization.
    auto future = stream.launch(
        spert::Grid(1),
        [](spert::Context *, SpineDefaultLegacyGraphExecutor * executor, SpineOperator * operator_impl) {
            operator_impl->KernelDispatch(*executor);
        },
        this, &operator_impl);
    auto status = future.sync();
    SPINE_EXPECT(status == spert::Status::Ok, "spine-runtime KernelDispatch launch failed: {0}",
                 spert::to_string(status));
}

void SpineDefaultLegacyGraphExecutor::ReCompile() {
    for (int64_t i = 0; i < spine_operators_.size(); i++) {
        auto & op        = spine_operators_.at(i);
        auto * op_handle = op.get();
        try {
            op_handle->ReCompile(*this);
            op_handle->KernelReDispatch(*this);
            if (op_handle->IsFoldConstant() && !op_handle->IsStaticConst()) {
                op_handle->DoFoldConstant(*this);
            }
        } catch (const std::exception & e) {
            MaybeDumpSubgraph();
            SPINE_THROW_EX("operator recompile failed at node ({0})[{1}], spine graph {2} error message: {3}",
                           op->GetNode()->Name(), op->GetNode()->OpType(), subgraph_->Name(), e.what());
        }
    }

    MemoryReCompile();
    MaybeDumpSubgraph();
}

void SpineDefaultLegacyGraphExecutor::MemoryReCompileSequential() {
    constexpr int64_t max_buffer_block_size   = 8 * 1024 * 1024;
    constexpr int64_t extra_buffer_block_size = 1024 * 1024;
    int64_t           visited_start           = 0;
    int64_t           visited_buff_index      = 0;
    int64_t           visited_buff_size       = 0;

    for (int64_t i = 0; i < valid_intermediate_memorys_.size(); i++) {
        auto intermediate_memory = valid_intermediate_memorys_[i];
        AllocateOnnxTensorData(*intermediate_memory, true);

        bool is_buffer_offline = intermediate_memory->IsOutput() || intermediate_memory->IsConstant();
        if (!is_buffer_offline) {
            visited_buff_size +=
                intermediate_memory->GetBufferRawSize() + intermediate_memory->GetPackedBufferRawSize();
        }

        if (visited_buff_size > max_buffer_block_size || (i == valid_intermediate_memorys_.size() - 1)) {
            if (visited_buff_index >= valid_intermediate_buffers_.size()) {
                auto * allocated_intermediate_buffer =
                    reinterpret_cast<int8_t *>(AllocateData(visited_buff_size + extra_buffer_block_size));
                valid_intermediate_buffers_.push_back(
                    std::make_pair(allocated_intermediate_buffer, visited_buff_size + extra_buffer_block_size));
            } else {
                auto * allocated_intermediate_buffer      = valid_intermediate_buffers_[visited_buff_index].first;
                auto   allocated_intermediate_buffer_size = valid_intermediate_buffers_[visited_buff_index].second;
                if (allocated_intermediate_buffer_size < visited_buff_size) {
                    ReleaseData(allocated_intermediate_buffer);
                    valid_intermediate_buffers_[visited_buff_index] =
                        std::make_pair(reinterpret_cast<int8_t *>(AllocateData(visited_buff_size)), visited_buff_size);
                }
            }

            auto * intermediate_buffer =
                reinterpret_cast<int8_t *>(valid_intermediate_buffers_[visited_buff_index].first);
            for (int64_t j = visited_start; j <= i; j++) {
                bool is_j_buffer_offline =
                    valid_intermediate_memorys_[j]->IsOutput() || valid_intermediate_memorys_[j]->IsConstant();
                if (!is_j_buffer_offline) {
                    auto buffer_size        = valid_intermediate_memorys_[j]->GetBufferRawSize();
                    auto packed_buffer_size = valid_intermediate_memorys_[j]->GetPackedBufferRawSize();

                    if (buffer_size) {
                        valid_intermediate_memorys_[j]->SetBufferRaw(intermediate_buffer, buffer_size);
                        intermediate_buffer += buffer_size;
                    }

                    if (packed_buffer_size) {
                        valid_intermediate_memorys_[j]->SetPackedBufferRaw(intermediate_buffer, packed_buffer_size);
                        intermediate_buffer += packed_buffer_size;
                    }
                }
            }

            visited_buff_size = 0;
            visited_buff_index++;
            visited_start = i + 1;
        }
    }
}

void SpineDefaultLegacyGraphExecutor::AddKernels() {
    // Start a device stream only when an operator needs kernel initialization.
    std::unique_ptr<spert::Stream> stream;
    auto                           indices = subgraph_->GetSpineNodesInTopologicalOrder();
    for (auto index : indices) {
        auto & node            = *(subgraph_->GetSpineNode(index));
        auto * operator_handel = GetOperator(node);
        if (operator_handel) {
            continue;
        }

        try {
            // ── Create operator (built-in or plugin) ──
            auto new_operator_impl = SpineOperatorManager::CreateOperator(*this, node);

            SPINE_EXPECT(new_operator_impl, "DefaultLegacy has no operator for {} ({})", node.Name(), node.OpType());
            if (new_operator_impl) {
                auto input_tensor_pkg_size  = new_operator_impl->InputTensorCount();
                auto output_tensor_pkg_size = new_operator_impl->OutputTensorCount();

                SPINE_EXPECT(output_tensor_pkg_size > 0, "output tensor size must be >= 0");

                auto & output_tensor_pkg_0 = new_operator_impl->GetOutputTensor(0);

                SPINE_EXPECT(output_tensor_pkg_0.tensor != nullptr, "output tensor must not be null");

                SPINE_EXPECT(output_tensor_pkg_0.tensor->tensor_info.shape.size() > 0,
                             "output tensor shape must be >= 0");

                SPINE_EXPECT(output_tensor_pkg_0.tensor->tensor_info.ElementCount() >= 0,
                             "output tensor numel must be >= 0");

                // ── Track 2 hook: Check for plugin dispatch overlays (AddDispatch) ──
                {
                    auto & overlay_mgr          = SpineDispatchOverlayManager::Instance();
                    bool   use_overlay_dispatch = false;
                    if (overlay_mgr.HasOverlay(node.OpType())) {
                        // Create a DispatchOnly plugin operator.
                        // It runs Compile + KernelDispatch; no shape inference.
                        auto plugin_op = overlay_mgr.CreateOperator(*this, node);
                        if (plugin_op) {
                            auto * plugin_dispatch = plugin_op->ReleaseComputeDispatch();
                            if (plugin_dispatch != nullptr) {
                                new_operator_impl->SetComputeDispatch(plugin_dispatch);
                                new_operator_impl->AdoptDispatchPlugin(std::move(plugin_op));
                                use_overlay_dispatch = true;
                                std::cerr << "[SpacemiT-EP] plugin overlay dispatch installed for " << node.OpType()
                                          << " " << node.Name();
                            }
                        }
                    }
                    if (!use_overlay_dispatch) {
                        if (!stream) {
                            stream = std::make_unique<spert::Stream>(options_.backend_handle, 1);
                        }
                        LaunchKernelDispatch(*new_operator_impl, *stream);
                    }
                }
                // ── End Track 2 hook ──

                auto * dispatch = new_operator_impl->GetComputeDispatch();

                SPINE_EXPECT(dispatch != nullptr, "can not find compute dispatch");

                new_operator_impl->KernelReDispatch(*this);
                if (new_operator_impl->IsFoldConstant()) {
                    new_operator_impl->DoFoldConstant(*this);
                }

                spine_operators_.push_back(std::move(new_operator_impl));
                SetOperator(node, spine_operators_.back().get());
            }
            if (!::spacemit::core::SpineMemoryCheck()) {
                SPINE_THROW_EX("memory check failed");
            }
        } catch (const std::exception & e) {
            MaybeDumpSubgraph();
            SPINE_THROW_EX("operator compile failed at node ({0})[{1}], spine graph {2} error message: {3}",
                           node.Name(), node.OpType(), subgraph_->Name(), e.what());
        }
    }

    if (!IsDynamic() && compile_options_.enable_blocklayout) {
        for (int64_t i = 0; i < spine_operators_.size(); i++) {
            auto & op        = spine_operators_.at(i);
            auto * op_handle = op.get();

            op_handle->ReCompileLayout(*this);
        }

        for (int64_t i = 0; i < spine_operators_.size(); i++) {
            auto & op        = spine_operators_.at(i);
            auto * op_handle = op.get();

            op_handle->ReCompileLayoutPost(*this);
        }
    }
}

void SpineDefaultLegacyGraphExecutor::AddOutputs() {
    for (auto tensor : subgraph_->GetGraphOutputs()) {
        auto _tensor_name = tensor->Name();

        auto * memory = GetMemory(*tensor);
        memory->SetOutput();
        outputs_.emplace(_tensor_name, memory);
    }
}

bool SpineDefaultLegacyGraphExecutor::IsOutput(SpineTensor & tensor) {
    auto & memory_name = tensor.Name();
    for (auto tensor : subgraph_->GetGraphOutputs()) {
        auto _tensor_name = tensor->Name();
        if (memory_name == _tensor_name) {
            return true;
        }
    }

    return false;
}

void SpineDefaultLegacyGraphExecutor::AllocateOnnxTensorData(OnnxTensorData & tensor_memory, bool fake_allocate) {
    if (tensor_memory.IsDominated()) {
        return;
    }
    const auto       data_type      = tensor_memory.tensor_info.dtype;
    size_t           byte_stride    = ::spacemit::core::DTypeBytes(data_type);
    constexpr size_t align_bytes    = size_t{ SPINE_CACHE_LINE };
    size_t           mc_align_bytes = size_t{ 4 };

    size_t buffer_size =
        ::spacemit::utils::ceil_align(tensor_memory.tensor_info.ElementCount() * byte_stride, align_bytes);
    buffer_size = std::max<size_t>(buffer_size, align_bytes);  // ensure at least align_bytes byte allocated
    size_t packed_buffer_size = 0;

    if (tensor_memory.IsPackedLayout()) {
        const auto &  shape      = tensor_memory.packed_tensor_info.shape;
        const int64_t mc         = shape[0];
        const int64_t aligned_mc = ::spacemit::utils::ceil_align(size_t(mc), mc_align_bytes);

        auto temp_shape    = shape;
        temp_shape[0]      = aligned_mc;
        const size_t numel = ::spacemit::core::ShapeSize(temp_shape.begin(), temp_shape.end());
        packed_buffer_size = ::spacemit::utils::ceil_align(numel * byte_stride, align_bytes);
    } else {
        packed_buffer_size = 0;
    }

    if (fake_allocate) {
        tensor_memory.SetBufferRaw(nullptr, buffer_size);
        tensor_memory.SetPackedBufferRaw(nullptr, packed_buffer_size);
    } else {
        auto mem = AllocateData(buffer_size + packed_buffer_size);

        SPINE_EXPECT(mem != nullptr, "allocate memory failed for tensor {0}", tensor_memory.GetGraphTensor()->Name());

        if (tensor_memory.GetBufferRaw() != nullptr) {
            ReleaseData(tensor_memory.GetBufferRaw());
        }

        tensor_memory.SetBufferRaw(mem, buffer_size);

        if (tensor_memory.IsPackedLayout()) {
            auto * mem_bytes = reinterpret_cast<uint8_t *>(mem);
            tensor_memory.SetPackedBufferRaw(mem_bytes + buffer_size, packed_buffer_size);
        } else {
            tensor_memory.SetPackedBufferRaw(nullptr);
        }
    }
}

void * SpineDefaultLegacyGraphExecutor::AllocateData(size_t size, ::spacemit::core::SpineMemoryType type) {
    void * p = nullptr;
    switch (type) {
        case ::spacemit::core::SpineMemoryType::Default:
#if USE_FILO_MEMORY_POOL
            p = ::spacemit::core::SpineMemoryAlloc(size);
#else
            p = options_.allocate ? options_.allocate(options_.allocator, size) : core::SpineMemoryAlloc(size);
#endif
            break;
        case ::spacemit::core::SpineMemoryType::MMZ:
            p = ::spacemit::core::SpineMMZMemoryAlloc(size);
            break;
        default:
            break;
    }

    SPINE_EXPECT(p != nullptr, "allocate memory failed, size: {0}, type: {1}", size, static_cast<int>(type));

    TrackAllocation(p, type);
    return p;
}

void SpineDefaultLegacyGraphExecutor::TrackAllocation(void * data, ::spacemit::core::SpineMemoryType type) {
    if (data == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(allocation_mutex_);
    auto [it, inserted] = tracked_allocations_.try_emplace(data, type);
    if (!inserted) {
        it->second = type;
    }
}

bool SpineDefaultLegacyGraphExecutor::UntrackAllocation(void * data, ::spacemit::core::SpineMemoryType type) {
    if (data == nullptr) {
        return false;
    }

    std::lock_guard<std::mutex> lock(allocation_mutex_);
    auto                        it = tracked_allocations_.find(data);
    if (it == tracked_allocations_.end() || it->second != type) {
        return false;
    }

    tracked_allocations_.erase(it);
    return true;
}

void SpineDefaultLegacyGraphExecutor::ReleaseTrackedAllocations() {
    ::spacemit::utils::spine_hash_map<void *, ::spacemit::core::SpineMemoryType> allocations;
    {
        std::lock_guard<std::mutex> lock(allocation_mutex_);
        allocations.swap(tracked_allocations_);
    }

    // This fallback is only used during executor teardown, after operator-owned cleanup has run.
    for (auto & allocation : allocations) {
        ReleaseData(allocation.first, allocation.second);
    }
}

void SpineDefaultLegacyGraphExecutor::ReleaseData(void * data, ::spacemit::core::SpineMemoryType type) {
    if (data == nullptr) {
        return;
    }

    UntrackAllocation(data, type);
    switch (type) {
        case ::spacemit::core::SpineMemoryType::Default:
#if USE_FILO_MEMORY_POOL
            ::spacemit::core::SpineMemoryFree(data);
#else
            if (options_.release) {
                options_.release(options_.allocator, data);
            } else {
                core::SpineMemoryFree(data);
            }
#endif
            break;
        case ::spacemit::core::SpineMemoryType::MMZ:
            ::spacemit::core::SpineMMZMemoryFree(data);
            break;
        default:
            break;
    }
}

void SpineDefaultLegacyGraphExecutor::AllocateWorkspaceBuffer(size_t size) {
    size = ((size + SPINE_CACHE_LINE - 1) / SPINE_CACHE_LINE) * SPINE_CACHE_LINE;
    if (size > workspace_buffer_size_) {
        workspace_buffer_size_ = size;
        ReleaseData(workspace_buffer_);
        workspace_buffer_ = AllocateData(workspace_buffer_size_);
    }
}

OnnxTensorData * SpineDefaultLegacyGraphExecutor::GetMemory(SpineTensor & tensor) {
    auto & memory_name = tensor.Name();
    if (memory_name.empty()) {
        return nullptr;
    }

    if (Contains(initializer_views_, memory_name)) {
        return &initializer_views_.at(memory_name);
    }

    if (const auto * initializer = GetInitializerData(memory_name)) {
        auto [initializer_view, inserted] = initializer_views_.try_emplace(memory_name, *initializer);
        if (inserted) {
            initializer_view->second.SetGraphTensor(&tensor);
        }
        return &initializer_view->second;
    }

    if (Contains(inputs_, memory_name)) {
        return &(inputs_.at(memory_name));
    }

    if (Contains(intermediates_, memory_name)) {
        return &(intermediates_.at(memory_name));
    }

    SPINE_THROW_EX("can not find memory for tensor {0} in graph {1}", memory_name, subgraph_->Name());
}

void SpineDefaultLegacyGraphExecutor::SetMemory(SpineTensor &          tensor,
                                                const OnnxTensorInfo & tensor_info,
                                                void *                 buffer) {
    const auto & memory_name = tensor.Name();
    // Some legacy operators propagate their input's physical descriptor.
    // Recover a declared scalar only for its one-element backing.
    tensor.ClearRuntimeMeta();
    const bool scalar = tensor_info.shape.empty() ||
                        (tensor_info.shape == SpineDims{ 1 } && tensor.HasKnownRank() && tensor.Dim().empty());
    const auto dtype = tensor_info.dtype == core::dtype::kUInt8 && tensor.Type() == core::dtype::kBool ?
                           core::dtype::kBool :
                           tensor_info.dtype;
    tensor.SetRuntimeMeta(scalar ? SpineDims{} : tensor_info.shape, dtype);

    const auto storage  = LegacyStorage(tensor_info);
    auto [it, inserted] = intermediates_.try_emplace(memory_name, storage, buffer, &tensor);
    auto & memory       = it->second;
    if (!inserted) {
        if (IsDynamic()) {
            memory.tensor_info = storage;
        } else {
            SPINE_EXPECT(memory.tensor_info.dtype == storage.dtype && memory.tensor_info.shape == storage.shape &&
                             memory.IsScalar() == scalar,
                         "static DefaultLegacy tensor {} already exists with different shape/dtype", memory_name);
        }
    }
    memory.SetScalar(scalar);
}

SpineComputeContext * SpineDefaultLegacyGraphExecutor::InitializeComputeContexts() {
    for (auto & context : spine_compute_contexts_) {
        context.tnum          = options_.num_threads;
        context.tid_offset    = options_.profile_thread_offset;
        context.spine_profile = options_.profile;
        context.spert_ctx     = nullptr;
        context.SetWorkspaceBuffer(workspace_buffer_);
    }
    return spine_compute_contexts_.data();
}

void SpineDefaultLegacyGraphExecutor::MemoryReCompile() {
#if defined(SPINE_MEMORY_OPT_ENABLE)
    if (!IsDynamic()) {
        MemoryReCompileWithReuse();
        return;
    }
#endif
    MemoryReCompileSequential();
}

void SpineDefaultLegacyGraphExecutor::CompileInputs(
    const ::spacemit::utils::spine_hash_map<std::string, OnnxTensorData> & inputs) {
    RuntimeStageLog("Compile begin");
    if (!shape_key_.empty() && !IsDynamic() && shape_inputs_.empty()) {
        RuntimeStageLog("Compile skip static shape");
        return;
    }

    // A graph without runtime inputs still needs an initial compilation.
    std::string key = "default_legacy|";

    auto parse_shape_key = [&](const SpineDims & shape) {
        for (auto dim : shape) {
            std::ostringstream output;
            output << dim;
            key += output.str();
            key += ",";
        }
        key += "|";
    };

    for (const auto & binding : GetRuntimeInputs()) {
        const auto & tensor_name = ordered_inputs_[binding.index];
        if (Contains(inputs, tensor_name)) {
            parse_shape_key(binding.tensor->Info().shape);
        } else if (Contains(inputs_, tensor_name)) {
            const auto & prior = inputs_.at(tensor_name);
            parse_shape_key(prior.IsScalar() ? SpineDims{} : prior.tensor_info.shape);
        } else {
            SPINE_THROW_EX("no such input exists {0} for graph {1}", tensor_name, subgraph_->Name());
        }
        if (shape_inputs_.count(tensor_name)) {
            const auto & metadata = *binding.tensor;
            const auto   bytes    = static_cast<size_t>(metadata.Info().GetMemSize());
            key += std::to_string(bytes) + ":";
            if (bytes) {
                key.append(static_cast<const char *>(metadata.GetBufferRaw()), bytes);
            }
            key += "|";
        }
    }

    if (!shape_key_.empty() && !IsDynamic()) {
        SPINE_EXPECT(key == shape_key_, "static DefaultLegacy shape metadata changed");
        return;
    }

    if (key != shape_key_) {
        if (!shape_key_.empty()) {
            shape_key_ = key;
            RuntimeStageLog("Compile ReCompile begin");
            ReCompile();
            RuntimeStageLog("Compile ReCompile end");
            return;
        }
        shape_key_ = key;
    } else {
        RuntimeStageLog("Compile MemoryReCompile cached begin");
        MemoryReCompile();
        RuntimeStageLog("Compile MemoryReCompile cached end");
        return;
    }

    RuntimeStageLog("Compile input setup begin");
    inputs_.clear();
    outputs_.clear();

    for (auto * nodearg : subgraph_->GetGraphInputs()) {
        const auto & tensor_name = nodearg->Name();

        if (GetInitializerData(tensor_name) != nullptr) {
            continue;
        }
        if (!Contains(inputs, tensor_name)) {
            SPINE_THROW_EX("no such input {0} exists for graph {1}", tensor_name, subgraph_->Name());
        }

        auto   tensor_data = inputs.at(tensor_name);
        auto * tensor      = subgraph_->GetSpineTensor(tensor_name);
        tensor_data.SetGraphTensor(tensor);

        if (HasInitializerName(tensor_name)) {
            tensor_data.SetConstant();
            BindInitializerData(tensor_name, tensor_data);
        } else {
            inputs_.emplace(tensor_name, tensor_data);
        }
    }

    RuntimeStageLog("Compile AllocateWorkspaceBuffer begin");
    AllocateWorkspaceBuffer(::spacemit::core::SPACEMIT_EP_DEFAULT_WORKSPACE_SIZE);
    RuntimeStageLog("Compile AllocateWorkspaceBuffer end");

    RuntimeStageLog("Compile AddKernels begin");
    AddKernels();
    RuntimeStageLog("Compile AddKernels end");

    RuntimeStageLog("Compile AddOutputs begin");
    AddOutputs();
    RuntimeStageLog("Compile AddOutputs end");

    RuntimeStageLog("Compile execution order begin");
    for (int64_t i = 0; i < static_cast<int64_t>(spine_operators_.size()); ++i) {
        auto & op        = spine_operators_.at(i);
        auto * op_handle = op.get();
        if (op_handle->use_count() <= 0) {
            for (int64_t j = 0; j < static_cast<int64_t>(op_handle->GetNode()->OutputCount()); ++j) {
                auto & output_desc = op_handle->GetNode()->Output(j);
                if (!Contains(outputs_, output_desc.Name())) {
                    GetMemory(output_desc)->SetDominator(&null_tensor_dominator_);
                }
            }
        } else if (op_handle->is_overlap()) {
        } else if (op_handle->IsFoldConstant()) {
        } else {
            spine_operators_execution_order_.push_back(i);
        }
    }

    for (auto & tensor_memory_pkg : intermediates_) {
        auto & tensor_memory = tensor_memory_pkg.second;
        if (!tensor_memory.IsDominated() && !tensor_memory.IsConstant()) {
            valid_intermediate_memorys_.push_back(&tensor_memory);
        }
    }

    RuntimeStageLog("Compile MemoryReCompile begin");
    MemoryReCompile();
    RuntimeStageLog("Compile MemoryReCompile end");

    RuntimeStageLog("Compile MaybeDumpSubgraph begin");
    MaybeDumpSubgraph();
    RuntimeStageLog("Compile end");
}

void SpineDefaultLegacyGraphExecutor::SetMemoryStructure() {
    ::spacemit::utils::spine_hash_map<int, int> outdegrees;
    auto                                        indices = subgraph_->GetSpineNodesInTopologicalOrder();

    std::vector<SpineNode *> nodes_will_be_executed;
    for (auto i : spine_operators_execution_order_) {
        auto & op         = spine_operators_.at(i);
        auto * op_handle  = op.get();
        auto * spine_node = op_handle->GetNode();
        nodes_will_be_executed.push_back(spine_node);
    }

    for (auto & inter_ : intermediates_) {
        auto & tensor_data = inter_.second;
        auto   tensor_name = inter_.first;
        auto * _tensor     = subgraph_->GetSpineTensor(tensor_name);
        if (_tensor) {
            tensordata_to_spine_tensor_[&tensor_data] = _tensor;
        } else {
            // Scratch tensors without a semantic graph value have no graph lifespan.
            continue;
        }
    }

    size_t                                                           global_time = 0;
    ::spacemit::utils::spine_hash_map<std::string, std::vector<int>> tensor_lifespans;
    tensor_lifespans.reserve(valid_intermediate_memorys_.size());
    for (auto & inter_ : intermediates_) {
        auto & tensor_name = inter_.first;
        auto & tensor_data = inter_.second;
        auto * _tensor     = tensordata_to_spine_tensor_[&tensor_data];
        if (_tensor && IsValidOnlineMemory(*_tensor, intermediates_)) {
            tensor_lifespans[tensor_name] = std::vector<int>(2, -1);
        }
    }

    std::vector<SpineTensor *> prior_dominator_tensors;
    for (auto inner_index : spine_operators_execution_order_) {
        auto * op         = spine_operators_.at(inner_index).get();
        auto * spine_node = op->GetNode();
        if (spine_node->OutputCount() == 0) {
            continue;
        }

        std::set<std::string> node_root_dominator_names;
        std::set<std::string> node_prior_dominator_names;

        for (size_t output_index = 0; output_index < spine_node->OutputCount(); ++output_index) {
            // Optional outputs have no tensor or memory lifespan.
            if (spine_node->Outputs()[output_index] == nullptr) {
                continue;
            }
            auto & output_tensor = spine_node->Output(output_index);
            auto & tensor_name   = output_tensor.Name();

            if (intermediates_.count(tensor_name) > 0) {
                auto & tensor_memory    = intermediates_.at(tensor_name);
                auto * dominator_tensor = FindRootDominator(&tensor_memory);
                auto * _tensor_memory   = tensordata_to_spine_tensor_[&tensor_memory];
                if (dominator_tensor != &null_tensor_dominator_) {
                    auto * spine_dominator_tensor = dominator_tensor->GetGraphTensor();
                    if (spine_dominator_tensor) {
                        node_root_dominator_names.insert(spine_dominator_tensor->Name());
                    }

                    auto * producer_node = _tensor_memory->GetProducer().GetNode();
                    FindPriorDominatorTensors(producer_node, prior_dominator_tensors, intermediates_,
                                              null_tensor_dominator_, tensordata_to_spine_tensor_);

                    for (auto * prior_dominator_tensor : prior_dominator_tensors) {
                        auto & prior_dominator_tensor_name = prior_dominator_tensor->Name();
                        if (tensor_lifespans.count(prior_dominator_tensor_name) > 0) {
                            node_prior_dominator_names.insert(prior_dominator_tensor_name);
                        }
                    }
                    prior_dominator_tensors.clear();
                }
            }
        }

        for (const auto & dominator_tensor_name : node_root_dominator_names) {
            if (tensor_lifespans.count(dominator_tensor_name) == 0) {
                continue;
            }

            auto & dominator_lifespan = tensor_lifespans[dominator_tensor_name];
            if (dominator_lifespan[0] == -1) {
                dominator_lifespan[0] = global_time;
            } else {
                dominator_lifespan[1] = global_time + 1;
            }
        }

        for (const auto & prior_dominator_tensor_name : node_prior_dominator_names) {
            tensor_lifespans[prior_dominator_tensor_name][1] = global_time + 1;
        }

        global_time++;
    }

    // Views exported as graph outputs must keep their root alive until the
    // final copy into caller-owned output storage.
    for (const auto & [name, output] : outputs_) {
        auto * root   = FindRootDominator(output);
        auto * tensor = root->GetGraphTensor();
        if (tensor && tensor_lifespans.count(tensor->Name())) {
            tensor_lifespans.at(tensor->Name())[1] = global_time + 1;
        }
    }
    for (auto & [key, vec] : tensor_lifespans) {
        if (vec[1] == -1) {
            vec[1] = global_time + 1;
        }
    }

    std::vector<::spacemit::storage::Gap>      gaps;
    std::optional<::spacemit::storage::Offset> offset;
    std::optional<::spacemit::storage::Offset> hint;
    int64_t                                    alignment = SPINE_CACHE_LINE;

    for (auto & [key, vec] : tensor_lifespans) {
        std::string id          = key;
        auto        start       = vec[0];
        auto        end         = vec[1];
        auto &      tensor_data = intermediates_[id];
        AllocateOnnxTensorData(tensor_data, true);
        total_buffer_size_ += tensor_data.GetPackedBufferRawSize() + tensor_data.GetBufferRawSize();
        memory_structure_.buffers.push_back({
            .id        = id,
            .lifespan  = { start, end },
            .size      = tensor_data.GetPackedBufferRawSize() + tensor_data.GetBufferRawSize(),
            .alignment = alignment,
            .gaps      = gaps,
            .offset    = offset,
            .hint      = hint
        });
    }
}

void SpineDefaultLegacyGraphExecutor::MemoryReCompileWithReuse() {
    SetMemoryStructure();
    int8_t * allocated_intermediate_buffer = nullptr;
    int64_t  memory_upper_bound            = 0;
    int64_t  global_index                  = 0;
    int64_t  memory_capacity               = ceil(total_buffer_size_);
    memory_capacity            = ::spacemit::utils::ceil_align(memory_capacity, int64_t{ SPINE_CACHE_LINE });
    memory_structure_.capacity = memory_capacity;

    ::spacemit::storage::SolverParams                   params;
    ::spacemit::storage::Solver                         solver(params);
    absl::StatusOr<::spacemit::storage::MemorySolution> memory_solution = solver.Solve(memory_structure_);

    if (!memory_solution.ok()) {
        SPINE_THROW_EX("Fail to optimize memory for graph {0}", subgraph_->Name());
    }

    for (auto i = 0; i < memory_structure_.buffers.size(); i++) {
        std::pair<std::string, std::pair<int64_t, int64_t>> buffer_info;
        auto                                                buffer = memory_structure_.buffers[i];
        buffer_info.first                                          = buffer.id;
        buffer_info.second.first                                   = memory_solution->offsets[i];
        buffer_info.second.second                                  = memory_solution->offsets[i] + buffer.size;
        buffer_distribution_.push_back(buffer_info);
    }

    if (buffer_distribution_.size() == 0) {
        return;
    }

    absl::c_sort(buffer_distribution_,
                 [](const auto & a, const auto & b) { return a.second.second < b.second.second; });
    auto last_buffer = buffer_distribution_.back();
    auto max_height  = last_buffer.second.second;
    absl::c_sort(buffer_distribution_, [](const auto & a, const auto & b) { return a.second.first < b.second.first; });
    while (global_index < buffer_distribution_.size()) {
        memory_upper_bound            = ::spacemit::utils::ceil_align(max_height, int64_t{ SPINE_CACHE_LINE });
        allocated_intermediate_buffer = reinterpret_cast<int8_t *>(AllocateData(memory_upper_bound));
        valid_intermediate_buffers_.push_back(std::make_pair(allocated_intermediate_buffer, memory_upper_bound));

        for (auto i = global_index; i < buffer_distribution_.size(); i++) {
            auto   buffer_info   = buffer_distribution_[i];
            auto & buffer_name   = buffer_info.first;
            auto   buffer_offset = buffer_info.second.first;
            auto   buffer_height = buffer_info.second.second;

            if (buffer_height <= memory_upper_bound) {
                auto & intermediate_memory = intermediates_[buffer_name];
                if (!intermediate_memory.IsOutput()) {
                    auto buffer_size        = intermediate_memory.GetBufferRawSize();
                    auto packed_buffer_size = intermediate_memory.GetPackedBufferRawSize();
                    if (buffer_size) {
                        intermediate_memory.SetBufferRaw(allocated_intermediate_buffer + buffer_offset, buffer_size);
                    }
                    if (packed_buffer_size) {
                        intermediate_memory.SetPackedBufferRaw(
                            allocated_intermediate_buffer + buffer_offset + buffer_size, packed_buffer_size);
                    }
                }

                global_index = i + 1;
            } else {
                SPINE_THROW_EX("Fail to alloc, buffer_height wrong.");
            }
        }
    }
}

}  // namespace spacemit::operators
