// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_graph_executor.h"

#include <atomic>
#include <exception>
#include <mutex>

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/tensor_layout.h"
#include "core/memory.h"
#include "spacemit_ep_core.h"

#include "backend/default/native_kernel.h"
#include "backend/default/operator_item.h"
#include "backend/default/operator_manager.h"
#include "backend/default/runtime_memory_plan.h"
#include "backend/default/tensor_layout_plan.h"
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_constant_preparation.h"
#include "paddle/common/shape_expression.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/frontend/frontend_optimize.h"
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/frontend/yolo_decode.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"

namespace spacemit::operator_impl {
namespace {
using core::SpineDims;
using framework::SpineGraphIOTensor;
using framework::SpineTensorInfo;
namespace frontend = cinn::tile_compiler;

// Owns metadata borrowed by DLTensor. Records never move after graph edges are wired.
struct BufferRecord {
    TensorLayout         layout;
    SpineDims            strides_elements;
    DLTensor             view{};
    int64_t              offset{ 0 };
    bool                 constant{ false };
    bool                 input{ false };
    bool                 prepared{ false };
    SpineGraphIOTensor * external_output{ nullptr };

    size_t Bytes() const { return static_cast<size_t>(layout.count * layout.element_bytes); }

    void Update(pir::Value value, TensorLayout next, int64_t next_offset = 0) {
        const auto next_dtype = frontend::PirTypeToDType(value.type().dyn_cast<pir::DenseTensorType>().dtype());
        SPINE_EXPECT(!prepared || (layout.shape == next.shape && view.dtype == next_dtype),
                     "Default immutable preparation metadata changed");
        layout     = std::move(next);
        offset     = next_offset;
        view.dtype = next_dtype;
        strides_elements.resize(layout.strides.size());
        std::transform(layout.strides.begin(), layout.strides.end(), strides_elements.begin(),
                       [&](int64_t stride) { return core::StrideInElements(stride, layout.element_bytes); });
        view =
            core::MakeTensor(view.data, next_dtype, layout.shape.size(), layout.shape.data(), strides_elements.data());
    }
};

// Keep SSA allocations in program order. Blocks are independent of value
// lifetimes: until a memory optimizer is introduced, no two results share a
// slot. Large tensors receive their own block rather than spanning groups.
struct SequentialMemory {
    struct Block {
        std::unique_ptr<void, decltype(&core::SpineMemoryFree)> storage{ nullptr, &core::SpineMemoryFree };
        size_t                                                  capacity{ 0 };
    };

    std::vector<Block>  blocks;
    std::vector<size_t> used_bytes;
    size_t              bytes{ 0 };

    bool Overlaps(const void * base, size_t span) const {
        for (const auto & block : blocks) {
            if (LayoutsOverlap(base, span, block.storage.get(), block.capacity)) {
                return true;
            }
        }
        return false;
    }

    void Plan(const std::vector<BufferRecord *> & records) {
        constexpr size_t group_bytes = 8 * 1024 * 1024;
        constexpr size_t alignment   = core::kSpineMemoryAlignment;

        struct Slot {
            BufferRecord * record;
            size_t         block;
            size_t         offset;
        };

        std::vector<Slot> slots;
        used_bytes.clear();
        bytes = 0;
        for (auto * record : records) {
            if (record->Bytes() == 0) {
                record->view.data = nullptr;
                continue;
            }
            SPINE_EXPECT(record->Bytes() <= static_cast<size_t>(INT64_MAX) - alignment + 1,
                         "Default memory size overflow");
            const size_t aligned = (record->Bytes() + alignment - 1) / alignment * alignment;
            if (used_bytes.empty() || aligned > group_bytes || used_bytes.back() > group_bytes - aligned) {
                used_bytes.push_back(0);
            }
            slots.push_back({ record, used_bytes.size() - 1, used_bytes.back() });
            used_bytes.back() += aligned;
            SPINE_EXPECT(bytes <= static_cast<size_t>(INT64_MAX) - aligned, "Default memory size overflow");
            bytes += aligned;
        }
        if (blocks.size() < used_bytes.size()) {
            blocks.resize(used_bytes.size());
        }
        for (size_t i = 0; i < used_bytes.size(); ++i) {
            if (blocks[i].capacity < used_bytes[i]) {
                auto * storage = core::SpineMemoryAlloc(used_bytes[i]);
                SPINE_EXPECT(storage, "Default memory allocation failed");
                blocks[i].storage.reset(storage);
                blocks[i].capacity = used_bytes[i];
            }
        }
        for (const auto & slot : slots) {
            slot.record->view.data = static_cast<uint8_t *>(blocks[slot.block].storage.get()) + slot.offset;
        }
    }
};

void ReadRuntimeIntInput(const SpineGraphIOTensor & tensor, std::vector<int64_t> * values) {
    SPINE_EXPECT(tensor.IsPresent(), "Default runtime shape input is missing");
    const auto & info = tensor.Info();
    SPINE_EXPECT((info.dtype == core::dtype::kInt64 || info.dtype == core::dtype::kInt32) && info.shape.size() <= 1,
                 "Default runtime shape input must be a scalar or 1D INT32/INT64 tensor");
    const int64_t count = info.ElementCount();
    SPINE_EXPECT(count >= 0 && static_cast<size_t>(count) <= ::common::shape_expr::kMaxElements,
                 "Default runtime shape input exceeds supported length");
    const void * raw = tensor.GetBufferRaw();
    SPINE_EXPECT(count == 0 || raw != nullptr, "Default runtime shape input has no storage");
    values->resize(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        (*values)[static_cast<size_t>(i)] = info.dtype == core::dtype::kInt64 ? static_cast<const int64_t *>(raw)[i] :
                                                                                static_cast<const int32_t *>(raw)[i];
    }
}

}  // namespace

struct SpineDefaultGraphExecutor::Impl {
    // Declaration order keeps IR and buffer records alive through item destruction.
    frontend::SpineGraphImportResult                              imported;
    SequentialMemory                                              persistent_memory;
    RuntimeMemoryPlan                                             runtime_memory;
    std::unique_ptr<void, decltype(&core::SpineMemoryFree)>       workspace{ nullptr, &core::SpineMemoryFree };
    size_t                                                        workspace_capacity{ 0 };
    std::unordered_map<pir::Value, std::unique_ptr<BufferRecord>> buffers;
    std::vector<std::unique_ptr<OperatorItem>>                    items, preparation_items;
    bool                                                          preparation_complete{ false };
    std::vector<std::pair<pir::Value, SpineGraphIOTensor *>>      inputs;
    std::vector<size_t>                                           shape_value_inputs;
    std::vector<std::pair<pir::Value, SpineGraphIOTensor *>>      outputs;
    std::vector<pir::Value>                                       output_sources;

    struct Binding {
        BufferRecord * member;
        BufferRecord * owner;
        int64_t        offset;
    };

    TensorLayoutPlan            layout_plan;
    std::vector<Binding>        external_aliases;
    std::vector<OperatorItem *> executable_items;
    std::vector<BufferRecord *> readonly_boundaries;
    int64_t                     prepared_workers{ 0 };
    bool                        dispatched{ false };
    bool                        ready{ false };

    // The active plan lends its metadata and dispatches to the stable SSA records
    // and items. Inactive plans never retain an arena, workspace or caller address.
    struct TensorState {
        pir::Type    type;
        TensorLayout layout;
        SpineDims    strides;
        DLDataType   dtype{};
        int64_t      offset{ 0 };
    };

    struct ShapePlan {
        std::vector<int64_t>                          signature;
        std::vector<TensorState>                      tensors;
        std::vector<pir::Attribute>                   paddings;
        std::vector<std::unique_ptr<ComputeDispatch>> dispatches;
        RuntimeMemoryPlan::Placement                  placement;
        size_t                                        workspace_bytes{ 0 };
        size_t                                        last_used{ 0 };
    };

    std::vector<std::pair<pir::Value, BufferRecord *>>    runtime_values;
    std::vector<std::pair<pir::Operation *, std::string>> padding_attrs;
    std::vector<ShapePlan>                                plans{ 1 };
    size_t                                                active{ 0 }, generation{ 0 }, cache_hits{ 0 };

    void IndexShapeState() {
        for (auto value : layout_plan.Values()) {
            auto & record = Record(value);
            if (!record.prepared) {
                runtime_values.emplace_back(value, &record);
            }
        }
        // Bound inference writes concrete pads on semantic and specialized convolutions.
        for (auto & op : *imported.program->block()) {
            if (op.HasAttribute("padding_algorithm") || op.HasAttribute("logical_paddings")) {
                padding_attrs.emplace_back(&op, "paddings");
                padding_attrs.emplace_back(&op, "pads");
            }
        }
    }

    void SaveShape(ShapePlan & plan) {
        plan.tensors.clear();
        plan.tensors.reserve(runtime_values.size());
        for (auto & [value, record] : runtime_values) {
            plan.tensors.push_back({ value.type(), std::move(record->layout), std::move(record->strides_elements),
                                     record->view.dtype, record->offset });
            record->view = {};
        }
        plan.paddings.clear();
        for (const auto & [op, key] : padding_attrs) {
            plan.paddings.push_back(op->attribute(key));
        }
    }

    void RestoreShape(ShapePlan & plan) {
        for (size_t i = 0; i < runtime_values.size(); ++i) {
            auto & [value, record] = runtime_values[i];
            auto & saved           = plan.tensors[i];
            value.set_type(saved.type);
            record->layout           = std::move(saved.layout);
            record->strides_elements = std::move(saved.strides);
            record->offset           = saved.offset;
            record->view             = core::MakeTensor(nullptr, saved.dtype, record->layout.shape.size(),
                                                        record->layout.shape.data(), record->strides_elements.data());
        }
        for (size_t i = 0; i < padding_attrs.size(); ++i) {
            const auto & [op, key] = padding_attrs[i];
            if (plan.paddings[i]) {
                op->set_attribute(key, plan.paddings[i]);
            } else {
                op->erase_attribute(key);
            }
        }
    }

    bool SwitchPlan(const std::vector<int64_t> & key, size_t capacity, const NativeKernelOptions & options) {
        ready = false;
        if (plans.size() == 1) {
            IndexShapeState();
        }
        auto & previous = plans[active];
        SaveShape(previous);
        previous.dispatches.resize(executable_items.size());
        for (size_t i = 0; i < executable_items.size(); ++i) {
            executable_items[i]->SwapDispatch(previous.dispatches[i]);
        }

        auto target =
            std::find_if(plans.begin(), plans.end(), [&](const auto & plan) { return plan.signature == key; });
        const bool hit = target != plans.end();
        if (!hit && plans.size() < capacity) {
            // Until the first eviction, slot zero still contains the original binding.
            // Select under the original kernel contract without scheduling
            // that shape. BindForwardPlan will bind the requested shape once.
            RestoreShape(plans.front());
            for (auto * item : executable_items) {
                item->SelectForNewPlan(options);
            }
            SaveShape(plans.front());
            active = plans.size();
            plans.emplace_back();
            return false;
        }
        if (hit) {
            RestoreShape(*target);
            ++cache_hits;
        } else {
            target = std::min_element(plans.begin(), plans.end(),
                                      [](const auto & a, const auto & b) { return a.last_used < b.last_used; });
            target->tensors.clear();
        }
        active = static_cast<size_t>(target - plans.begin());
        for (size_t i = 0; i < executable_items.size(); ++i) {
            executable_items[i]->SwapDispatch(target->dispatches[i]);
        }
        return hit;
    }

    BufferRecord & Record(pir::Value value) {
        auto it = buffers.find(value);
        SPINE_EXPECT(it != buffers.end(), "Default operand has no buffer record");
        return *it->second;
    }

    void UpdateRecords() {
        auto       layouts = layout_plan.Resolve();
        const auto update  = [&](pir::Value value, TensorLayout layout, int64_t offset = 0) {
            if (!value) {
                return;
            }
            auto & record = buffers[value];
            if (!record) {
                record = std::make_unique<BufferRecord>();
            }
            record->Update(value, std::move(layout), offset);
            const auto * data = imported.tensor_data.Find(value);
            record->constant  = record->constant || data != nullptr;
            if (data) {
                SPINE_EXPECT(data->size() == record->Bytes(), "Default constant payload size mismatch");
                SPINE_EXPECT(!record->prepared || record->view.data == data->data(),
                              "Default initializer storage changed after preparation");
            }
        };
        for (auto value : layout_plan.Values()) {
            auto & resolved = layouts.at(value);
            update(value, std::move(resolved.layout), resolved.offset);
        }
        for (auto & op : *imported.program->block()) {
            if (auto init = op.dyn_cast<paddle::dialect::ModuleInitOp>()) {
                for (auto & prepared : *init.body()) {
                    for (auto value : prepared.results()) {
                        const auto type = value.type().dyn_cast<pir::DenseTensorType>();
                        update(value, TensorLayout(common::vectorize<int64_t>(type.dims()),
                                                   frontend::PirTypeToDType(type.dtype())));
                        Record(value).constant = true;
                    }
                }
                for (auto value : op.results()) {
                    Record(value).constant = true;
                }
            }
        }
        for (const auto & binding : inputs) {
            auto & record    = Record(binding.first);
            record.input     = true;
            record.view.data = nullptr;
        }
    }

    std::unique_ptr<OperatorItem> CreateItem(const pir::Operation & operation) {
        auto                    item = OperatorManager::CreateOperator(operation);
        std::vector<DLTensor *> input_views, output_views;
        std::vector<bool>       constants;
        for (uint32_t i = 0; i < operation.num_operands(); ++i) {
            const auto value = operation.operand_source(i);
            input_views.push_back(value ? &Record(value).view : nullptr);
            constants.push_back(value && Record(value).constant);
        }
        for (uint32_t i = 0; i < operation.num_results(); ++i) {
            output_views.push_back(&Record(operation.result(i)).view);
        }
        item->GetInputs()         = std::move(input_views);
        item->GetOutputs()        = std::move(output_views);
        item->GetConstantInputs() = std::move(constants);
        return item;
    }

    void MaterializeOutputAliases() {
        output_sources = imported.outputs;
        std::unordered_set<pir::Value>       seen;
        const std::unordered_set<pir::Value> graph_inputs(imported.inputs.begin(), imported.inputs.end());
        pir::Builder builder(imported.program->module_op().ir_context(), imported.program->block());
        builder.SetInsertionPointToBlockEnd(imported.program->block());
        for (size_t i = 0; i < imported.outputs.size(); ++i) {
            auto &     output = imported.outputs[i];
            const auto root   = pir::InplaceStorageRoot(output);
            output_sources[i] = pir::ExactViewRoot(output);
            auto * producer   = root.defining_op();
            if (!seen.insert(root).second || graph_inputs.count(root) || imported.tensor_data.Find(root) ||
                (producer && producer->isa<paddle::dialect::ModuleInitOp>())) {
                output = builder.Build<paddle::dialect::CopyOp>(output).result(0);
            }
        }
    }

    void BindConstants() {
        for (auto & [value, record] : buffers) {
            const auto * data = imported.tensor_data.Find(value);
            if (!data) {
                continue;
            }
            SPINE_EXPECT(record->constant && data->size() == record->Bytes(),
                         "Default initializer payload size mismatch");
            record->view.data = const_cast<uint8_t *>(data->data());
            record->prepared  = true;
        }
    }

    void CreateItems() {
        SPINE_EXPECT(items.empty() && preparation_items.empty(), "Default item lists are immutable");
        std::unordered_set<pir::Value> constants;
        for (auto value : imported.tensor_data.Initializers()) {
            if (imported.tensor_data.Find(value)) {
                constants.insert(value);
            }
        }
        bool found_init = false;
        for (auto & operation : *imported.program->block()) {
            auto init = operation.dyn_cast<paddle::dialect::ModuleInitOp>();
            if (!init) {
                SPINE_EXPECT(operation.num_regions() == 0, "Default does not support this executable region: {}",
                             operation.name());
                items.push_back(CreateItem(operation));
                items.back()->SetBindingsValidated();
                if (!layout_plan.AliasOnly(&operation)) {
                    executable_items.push_back(items.back().get());
                }
                continue;
            }
            SPINE_EXPECT(!found_init, "Default requires at most one module_init");
            found_init  = true;
            auto * body = init.body();
            SPINE_EXPECT(!body->empty() && body->back().isa<pir::YieldOp>(),
                         "Default module_init requires a yield terminator");
            auto & yield = body->back();
            SPINE_EXPECT(yield.num_operands() == operation.num_results(),
                         "Default module_init yield/result arity mismatch");
            for (auto & prepared : *body) {
                if (&prepared == &yield) {
                    break;
                }
                SPINE_EXPECT(cinn::dialect::ir::HasConstantPreparationInputs(&prepared, constants),
                             "Default module_init contains nonconstant or impure operation {}", prepared.name());
                preparation_items.push_back(CreateItem(prepared));
                for (auto result : prepared.results()) {
                    constants.insert(result);
                }
            }
            for (uint32_t i = 0; i < operation.num_results(); ++i) {
                const auto source = yield.operand_source(i);
                SPINE_EXPECT(source && source.defining_op() && source.defining_op()->GetParent() == body &&
                                 constants.count(source),
                             "Default module_init must export materialized preparation results");
                const auto & from = Record(source);
                const auto & to   = Record(operation.result(i));
                SPINE_EXPECT(to.layout.shape == from.layout.shape && to.view.dtype == from.view.dtype,
                             "Default module_init result metadata mismatch");
                constants.insert(operation.result(i));
            }
        }
    }

    void PrepareConstants(const NativeKernelOptions & options) {
        SPINE_EXPECT(!preparation_complete, "Default preparation is immutable");
        std::vector<BufferRecord *> planned;
        for (auto & operation : *imported.program->block()) {
            if (auto init = operation.dyn_cast<paddle::dialect::ModuleInitOp>()) {
                for (auto & prepared : *init.body()) {
                    for (auto value : prepared.results()) {
                        planned.push_back(&Record(value));
                    }
                }
            }
        }
        persistent_memory.Plan(planned);
        // All wrappers and stable memrefs already exist. Initializing each
        // dispatch immediately before its prerun makes earlier prepared tensor
        // contents available to dispatches that read constant metadata.
        for (auto & item : preparation_items) {
            item->Prerun(options);
        }
        for (auto * record : planned) {
            record->prepared = true;
        }
        for (auto & operation : *imported.program->block()) {
            if (auto init = operation.dyn_cast<paddle::dialect::ModuleInitOp>()) {
                auto & yield = init.body()->back();
                for (uint32_t i = 0; i < operation.num_results(); ++i) {
                    auto & record    = Record(operation.result(i));
                    record.view.data = Record(yield.operand_source(i)).view.data;
                    record.prepared  = true;
                }
            }
        }
        preparation_complete = true;
    }

    enum class PlacementMode { Transient, Build, Restore };

    void PlanRuntimeMemory(PlacementMode mode) {
        external_aliases.clear();
        readonly_boundaries.clear();
        std::vector<Binding>                       internal_aliases;
        std::vector<RuntimeMemoryPlan::Allocation> planned;
        for (const auto & group : layout_plan.Groups()) {
            auto &         root     = Record(group.root);
            const bool     borrowed = root.constant || root.input;
            BufferRecord * anchor   = &root;
            for (auto value : group.members) {
                if (Record(value).external_output) {
                    anchor = &Record(value);
                }
            }
            auto & bindings = borrowed || anchor->external_output ? external_aliases : internal_aliases;
            if (borrowed) {
                readonly_boundaries.push_back(&root);
            }
            for (auto value : group.members) {
                auto & member = Record(value);
                if (&member != anchor) {
                    bindings.push_back({ &member, anchor, member.offset });
                }
            }
            if (!borrowed && !anchor->external_output && group.begin != SIZE_MAX) {
                planned.push_back({ &anchor->view, static_cast<size_t>(anchor->layout.span), group.begin, group.end });
            }
        }
        // Groups have stable ordering. A placement retains only block sizes
        // and relative offsets. Always rebind the current owners and aliases.
        if (mode == PlacementMode::Transient) {
            runtime_memory.Plan(planned);
        } else {
            auto & placement = plans[active].placement;
            if (mode == PlacementMode::Build) {
                placement = RuntimeMemoryPlan::Build(planned);
            }
            runtime_memory.Apply(planned, placement);
        }
        BindAliases(internal_aliases);
        for (const auto & binding : internal_aliases) {
            binding.member->layout.ValidateBase(binding.member->view.data);
        }
    }

    static void BindAliases(const std::vector<Binding> & bindings) {
        for (const auto & binding : bindings) {
            binding.member->view.data = binding.member->layout.span == 0 ?
                                            nullptr :
                                            static_cast<uint8_t *>(binding.owner->view.data) + binding.offset;
        }
    }
};

SpineDefaultGraphExecutor::SpineDefaultGraphExecutor(std::unique_ptr<framework::SpineGraph>  graph,
                                                     const framework::SpineExecutorOptions & options,
                                                     const SpineDefaultExecutorOptions &     compile_options) :
    framework::SpineGraphExecutor(std::move(graph), options),
    compile_options_(compile_options) {
    SPINE_EXPECT(compile_options_.shape_bucket_size > 0, "Default shape bucket size must be positive");
}

SpineDefaultGraphExecutor::~SpineDefaultGraphExecutor() = default;

NativeKernelOptions SpineDefaultGraphExecutor::KernelOptions() const {
    NativeKernelOptions options;
    options.arch             = GetCoreInfoU64();
    options.vector_bits      = spert::backend_info(GetBackendHandle()).vlen * 8;
    options.workers          = GetThreadNum();
    options.shared_mem_bytes = GetSharedMemSize();
    return options;
}

void SpineDefaultGraphExecutor::Compile() {
    try {
        if (!impl_) {
            CompileProgram();
        }
        auto                   key = InputSignature();
        // Capture only the value-dependent shape ports. ReCompile must use
        // the same bytes that determined this invocation's signature.
        std::vector<SpineDims> snapshot(impl_->shape_value_inputs.size());
        for (size_t i = 0; i < snapshot.size(); ++i) {
            auto & values = snapshot[i];
            ReadRuntimeIntInput(*impl_->inputs[impl_->shape_value_inputs[i]].second, &values);
            key.push_back(static_cast<int64_t>(values.size()));
            key.insert(key.end(), values.begin(), values.end());
        }
        if (impl_->ready && key == impl_->plans[impl_->active].signature) {
            return;
        }
        if (impl_->ready && compile_options_.shape_bucket_size > 1 &&
            impl_->SwitchPlan(key, compile_options_.shape_bucket_size, KernelOptions())) {
            RefreshOutputs();
            // Arena blocks may have moved or been released. The shared
            // workspace never shrinks across successful bindings.
            impl_->PlanRuntimeMemory(Impl::PlacementMode::Restore);
            SPINE_EXPECT(impl_->workspace_capacity >= impl_->plans[impl_->active].workspace_bytes,
                         "Default cached workspace exceeds the retained capacity");
            impl_->ready = true;
        } else {
            ReCompile(snapshot);
            BindForwardPlan();
        }
        auto & plan    = impl_->plans[impl_->active];
        plan.signature = std::move(key);
        plan.last_used = ++impl_->generation;
        MaybeDumpSubgraph();
    } catch (const std::exception & error) {
        ResetCompiledState();
        SPINE_THROW_EX("Default compilation failed for graph {}: {}", GetGraphName(), error.what());
    } catch (...) {
        ResetCompiledState();
        throw;
    }
}

void SpineDefaultGraphExecutor::ResetCompiledState() {
    // Shape inference and redispatch mutate the plan in place. Discard it on
    // failure so the next request starts with the original source graph.
    impl_.reset();
    for (const auto & name : GetOrderedOutputs()) {
        Output(name).Clear();
    }
}

void SpineDefaultGraphExecutor::CompileProgram() {
    auto * region = subgraph_.get();
    // Validate source contracts before folding/CSE can erase the operation
    // carrying them. An old axis-broadcast schema is not trailing broadcast.
    for (const auto * node : region->GetSpineNodes()) {
        const auto & kind = node->OpType();
        const bool   binary =
            kind == "Add" || kind == "Mul" || kind == "Sub" || kind == "Div" || kind == "Pow" || kind == "PRelu";
        const auto & attrs = node->Attributes();
        SPINE_EXPECT(!binary || !((kind != "PRelu" && node->SinceVersion() > 0 && node->SinceVersion() < 7) ||
                                  attrs.count("axis") || attrs.count("broadcast")),
                     "Default does not support legacy axis broadcast at {} ({}, version {})", node->Name(), kind,
                     node->SinceVersion());
        SPINE_EXPECT(!attrs.count("activation") && !attrs.count("fused_activation"),
                     "Default source graph must leave activation fusion to the PIR frontend at {} ({})", node->Name(),
                     kind);
        SPINE_EXPECT(kind == "Gelu" || onnxruntime::spacemit::IsYoloDecodeSource(*node) ||
                         ((kind == "SkipSimplifiedLayerNormalization" || kind == "DynamicQuantizeMatMul" ||
                           kind == "DynamicQuantizeLSTM") &&
                          node->OpDomain() == framework::kMSDomain) ||
                         node->OpDomain().empty() || node->OpDomain() == "ai.onnx" ||
                         node->OpDomain() == "com.ms.internal.nhwc",
                     "Default unsupported source domain {} at {}", node->OpDomain(), node->Name());
    }
    auto next      = std::make_unique<Impl>();
    next->imported = frontend::SpineGraphImporter::Import(*region);
    frontend::FrontendOptimizer::Optimize(
        next->imported, cinn::common::MakeSpacemiTTarget(GetBackendHandle(), cinn::common::Target::OS::Linux),
        compile_options_.disable_float16_epilogue, compile_options_.dense_accuracy_level);
    next->MaterializeOutputAliases();
    next->layout_plan.Analyze(next->imported);
    std::unordered_map<pir::Value, size_t> input_index;
    for (size_t i = 0; i < next->imported.inputs.size(); ++i) {
        const auto & name  = next->imported.input_names.at(i);
        auto &       input = Input(name);
        SPINE_EXPECT(input.IsPresent(), "Default missing runtime input {}", name);
        input_index.emplace(next->imported.inputs[i], next->inputs.size());
        next->inputs.emplace_back(next->imported.inputs[i], &input);
    }
    std::unordered_set<size_t> shape_input_indices;
    for (auto & op : *next->imported.program->block()) {
        if (op.name() != "pd_op.reshape" || op.HasAttribute("shape") || op.num_operands() != 2 ||
            !op.operand_source(1)) {
            continue;
        }
        std::vector<pir::Value>        stack{ op.operand_source(1) };
        std::unordered_set<pir::Value> visited;
        while (!stack.empty()) {
            const auto value = stack.back();
            stack.pop_back();
            if (!value || !visited.insert(value).second) {
                continue;
            }
            if (const auto it = input_index.find(value); it != input_index.end()) {
                shape_input_indices.insert(it->second);
                continue;
            }
            auto * prod = value.defining_op();
            if (!prod || prod->name() == "pd_op.shape64") {
                continue;
            }
            for (auto operand : prod->operands_source()) {
                if (operand) {
                    stack.push_back(operand);
                }
            }
        }
    }
    next->shape_value_inputs.assign(shape_input_indices.begin(), shape_input_indices.end());
    std::sort(next->shape_value_inputs.begin(), next->shape_value_inputs.end());
    impl_ = std::move(next);
}

void SpineDefaultGraphExecutor::ReCompile(const std::vector<core::SpineDims> & snapshot) {
    SPINE_EXPECT(impl_, "Default is not compiled");
    impl_->ready   = false;
    auto * context = impl_->imported.program->module_op().ir_context();
    for (const auto & binding : impl_->inputs) {
        const auto & info      = binding.second->Info();
        auto         value     = binding.first;
        const auto   elem_type = frontend::DTypeToPirType(info.dtype, context);
        value.set_type(pir::DenseTensorType::get(context, elem_type, common::make_ddim(info.shape)));
    }
    {
        auto runtime = impl_->imported.tensor_data.ScopeRuntimeData();
        for (size_t i = 0; i < snapshot.size(); ++i) {
            runtime.BindInt64(impl_->inputs[impl_->shape_value_inputs[i]].first, snapshot[i]);
        }
        frontend::RunPassesInferShape(impl_->imported, frontend::ShapePhase::kBound, &runtime);
    }
    impl_->UpdateRecords();
    RefreshOutputs();
}

void SpineDefaultGraphExecutor::RefreshOutputs() {
    impl_->outputs.clear();
    for (auto & entry : impl_->buffers) {
        entry.second->external_output = nullptr;
    }
    for (size_t i = 0; i < impl_->imported.outputs.size(); ++i) {
        const auto & name   = impl_->imported.output_names.at(i);
        const auto   value  = impl_->imported.outputs[i];
        auto &       record = impl_->Record(value);
        auto &       memory = Output(name);
        memory.Reset(SpineTensorInfo(record.view.dtype, record.layout.shape));
        if (!record.constant && !record.input && !record.external_output) {
            record.external_output = &memory;
            record.view.data       = nullptr;
        }
        impl_->outputs.emplace_back(value, &memory);
    }
}

void SpineDefaultGraphExecutor::BindForwardPlan() {
    impl_->ready       = false;
    const auto options = KernelOptions();
    const bool first   = !impl_->dispatched;
    if (first) {
        impl_->BindConstants();
        impl_->CreateItems();
        impl_->PrepareConstants(options);
    }
    impl_->PlanRuntimeMemory(compile_options_.shape_bucket_size > 1 ? Impl::PlacementMode::Build :
                                                                      Impl::PlacementMode::Transient);
    size_t workspace_bytes = 0;
    for (auto * item : impl_->executable_items) {
        if (first) {
            item->KernelDispatch(options);
        } else {
            item->KernelReDispatch(options);
        }
        workspace_bytes = std::max(workspace_bytes, item->WorkspaceBytes());
    }
    // Workers synchronize between items, so their scratch lifetimes do not overlap.
    if (workspace_bytes > impl_->workspace_capacity) {
        auto * workspace = core::SpineMemoryAlloc(workspace_bytes);
        SPINE_EXPECT(workspace, "Default workspace allocation failed");
        impl_->workspace.reset(workspace);
        impl_->workspace_capacity = workspace_bytes;
    }
    impl_->plans[impl_->active].workspace_bytes = workspace_bytes;
    impl_->prepared_workers                     = options.workers;
    impl_->dispatched                           = true;
    impl_->ready                                = true;
}

void SpineDefaultGraphExecutor::BindRuntimeBuffers(uint32_t num_threads) {
    SPINE_EXPECT(impl_ && impl_->ready, "Default preparation did not complete");
    SPINE_EXPECT(impl_->prepared_workers == static_cast<int64_t>(num_threads),
                 "Default worker count changed without redispatch");
    for (const auto & binding : impl_->inputs) {
        auto &       record = impl_->Record(binding.first);
        const auto & info   = binding.second->Info();
        SPINE_EXPECT(info.shape == record.layout.shape && info.dtype == record.view.dtype,
                     "Default input metadata changed without redispatch");
        auto * data = binding.second->GetBufferRaw();
        SPINE_EXPECT(record.Bytes() == 0 || (data && binding.second->GetBufferRawSize() >= record.Bytes()),
                     "Default input is unbound or undersized");
        record.layout.ValidateBase(data);
        SPINE_EXPECT(!impl_->runtime_memory.Overlaps(data, record.layout.span) &&
                         !impl_->persistent_memory.Overlaps(data, record.layout.span),
                     "Default input overlaps executor-owned storage");
        record.view.data = data;
    }
    for (const auto & binding : impl_->outputs) {
        auto & record = impl_->Record(binding.first);
        SPINE_EXPECT(record.Bytes() == 0 ||
                         (binding.second->GetBufferRaw() && binding.second->GetBufferRawSize() >= record.Bytes()),
                     "Default output is unbound or undersized");
        SPINE_EXPECT(record.external_output == binding.second,
                     "Default output must have a distinct materialized SSA value");
        const auto & info = binding.second->Info();
        SPINE_EXPECT(info.shape == record.layout.shape && info.dtype == record.view.dtype,
                     "Default output metadata changed without redispatch");
        auto * data = binding.second->GetBufferRaw();
        record.layout.ValidateBase(data);
        SPINE_EXPECT(!impl_->runtime_memory.Overlaps(data, record.layout.span) &&
                         !impl_->persistent_memory.Overlaps(data, record.layout.span),
                     "Default output overlaps executor-owned storage");
        record.view.data = data;
    }
    // Preserve exact aliases of the same original output value. Explicit copy
    // results have distinct SSA identities, so overlap checks use provenance.
    for (size_t i = 0; i < impl_->outputs.size(); ++i) {
        const auto & binding     = impl_->outputs[i];
        const auto & record      = impl_->Record(binding.first);
        const void * destination = binding.second->GetBufferRaw();
        for (size_t j = 0; j < i; ++j) {
            const auto & other             = impl_->outputs[j];
            const void * other_destination = other.second->GetBufferRaw();
            if (impl_->output_sources[i] == impl_->output_sources[j] && destination == other_destination &&
                record.layout.SameMapping(impl_->Record(other.first).layout, record.view.dtype)) {
                continue;
            }
            SPINE_EXPECT(!LayoutsOverlap(destination, record.layout.span, other_destination,
                                         impl_->Record(other.first).layout.span),
                         "Default output destinations overlap");
        }
        for (const auto * other : impl_->readonly_boundaries) {
            if (destination == other->view.data && &impl_->Record(impl_->output_sources[i]) == other &&
                record.layout.SameMapping(other->layout, record.view.dtype)) {
                continue;
            }
            SPINE_EXPECT(!LayoutsOverlap(destination, record.layout.span, other->view.data, other->layout.span),
                         "Default output overlaps another live boundary or constant");
        }
    }
    Impl::BindAliases(impl_->external_aliases);
}

absl::Status SpineDefaultGraphExecutor::Predict() {
    SPINE_EXPECT(impl_ && impl_->ready, "Default is not ready");
    BindRuntimeBuffers(static_cast<uint32_t>(GetThreadNum()));
    spert::Stream stream(GetBackendHandle(), static_cast<uint32_t>(GetThreadNum()));
    const auto    start =
        options_.profile ? options_.profile->StartPoint(options_.profile_thread_offset) : core::GetTimeNow();
    std::atomic<bool>  failed{ false };
    std::mutex         error_mutex;
    std::exception_ptr first_error;
    auto future = stream.launch(spert::Grid(static_cast<uint32_t>(GetThreadNum())), [&](spert::Context * context) {
        const auto worker = static_cast<int64_t>(context->program_id(0));
        for (auto * item : impl_->executable_items) {
            if (!failed.load(std::memory_order_acquire)) {
                try {
                    const auto lane  = options_.profile_thread_offset + worker;
                    const auto begin = options_.profile ? options_.profile->StartPoint(lane) : core::GetTimeNow();
                    item->Predict(worker, GetThreadNum(), context, impl_->workspace.get());
                    if (options_.profile) {
                        options_.profile->EndPoint(core::SpineEventCategory::NODE_EVENT, item->Name(), begin, {}, lane);
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!first_error) {
                        first_error = std::current_exception();
                    }
                }
            }
            context->sync();
            if (failed.load(std::memory_order_acquire)) {
                break;
            }
        }
    });
    SPINE_EXPECT(future.valid() && future.sync() == spert::Status::Ok, "Default launch failed");
    if (first_error) {
        std::rethrow_exception(first_error);
    }
    if (options_.profile) {
        options_.profile->EndPoint(core::SpineEventCategory::SESSION_EVENT, GetGraphName(), start, {},
                                   options_.profile_thread_offset);
    }
    return absl::OkStatus();
}

std::string SpineDefaultGraphExecutor::DumpProgram() const {
    std::ostringstream out;
    if (impl_ && impl_->imported.program) {
        impl_->imported.program->Print(out);
    }
    return out.str();
}

const OperatorItem & SpineDefaultGraphExecutor::OperatorAt(size_t index) const {
    SPINE_EXPECT(impl_, "Default is not compiled");
    return *impl_->items.at(index);
}

size_t SpineDefaultGraphExecutor::PreparationOperatorCount() const {
    return impl_ ? impl_->preparation_items.size() : 0;
}

const OperatorItem & SpineDefaultGraphExecutor::PreparationOperatorAt(size_t index) const {
    SPINE_EXPECT(impl_, "Default is not compiled");
    return *impl_->preparation_items.at(index);
}

size_t SpineDefaultGraphExecutor::OperatorCount() const {
    return impl_ ? impl_->items.size() : 0;
}

size_t SpineDefaultGraphExecutor::TemporaryBytes() const {
    return impl_ ? impl_->runtime_memory.Bytes() : 0;
}

std::vector<size_t> SpineDefaultGraphExecutor::TemporaryBlockBytes() const {
    return impl_ ? impl_->runtime_memory.BlockBytes() : std::vector<size_t>{};
}

size_t SpineDefaultGraphExecutor::WorkspaceBytes() const {
    return impl_ ? impl_->workspace_capacity : 0;
}

size_t SpineDefaultGraphExecutor::ShapeCacheHits() const {
    return impl_ ? impl_->cache_hits : 0;
}

}  // namespace spacemit::operator_impl
