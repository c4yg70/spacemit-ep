// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// EmitC codegen for the SpacemiT tile-compiler path.
//
// This module generates the standalone C++ the host JIT-compiles (see
// SpineTileCompilerEmitCCompiler) and dlopen's back in. It is a pure string
// generator: it takes a plain-data request and returns source text, so it has no
// dependency on spine_operator / spine_framework / spert.
//
// One region's unit is three files -- a shared header and two sources that do not
// reference each other (see SpineEmitCUnit).
//
// The generated unit namespaces every exported symbol with the hex id of the
// owning SpineTileCompilerOperator so that several compiled regions loaded into
// one process never collide. Its shape matches the reference implementation at
// test/framework/impl_test_tile_compiler, lifted into the CINN backends tree.

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include "spine_kernel_ext/inc/spe_kernel_artifacts.h"
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/cinn/backends/codegen_c.h"
#include "paddle/cinn/ir/module.h"
#include "spacemit_epc_core.h"

namespace cinn::ir {
class Module;
}

namespace cinn {
namespace hlir {
namespace framework {
struct TileCompilerLowerResult;
}  // namespace framework
}  // namespace hlir
namespace backends {

struct KernelAbi;

// Allocation IDs share one region executor namespace. Pointer tables are
// runtime overhead, independent of the bufferization arena size and offsets.
inline constexpr int64_t kForwardArena = 1000;
inline constexpr int64_t kConstantArena = 2000;
inline constexpr int64_t kConstantPointerTable = 3000;
inline constexpr int64_t kIntermediatePointerTable = 4000;
inline constexpr int64_t kContribOperatorCtxTable = 5000;
inline constexpr int64_t kContribOperatorWorkspace = 6000;

/// One operator invocation emitted inside the generated Forward scheduler.
struct SpineEmitCOperatorCall {
    int64_t input_tensor_count{ 0 };
    int64_t output_tensor_count{ 0 };
};

/// One tensor slot that must be bound to outer (boundary) memory in Forward.
/// Used for subgraph inputs and outputs, which the generated Forward receives
/// via its `inputs[]` / `outputs[]` arguments.
struct SpineEmitCBoundaryBinding {
    int64_t tensor_slot{ 0 };
    int64_t external_index{ 0 };
};

/// One zero-copy section folded onto an EXTERNAL buffer (a graph input or
/// output): the section slot does not get its own allocation — its runtime
/// pointer is the external buffer pre-offset by the section's byte offset
/// (split sections read a graph input; concat producers write a graph-output
/// concat target). `is_input` selects which Forward argument array carries the
/// external buffer.
struct SpineEmitCBoundaryAlias {
    int64_t tensor_slot{ 0 };
    int64_t external_index{ 0 };
    bool    is_input{ false };
    int64_t offset{ 0 };
};

/// One view placement in an Init or Forward allocation block. buffer_index
/// selects the corresponding constant_buffer[] or intermediate_buffer[] slot.
struct SpineEmitCTensorAllocation {
    int64_t tensor_slot{ 0 };
    int64_t buffer_index{ 0 };
    int64_t offset{ 0 };
    int64_t size{ 0 };
};

/// One arena allocation block and the tensor slots placed inside it.
struct SpineEmitCAllocationBlock {
    int64_t                                 id{ 0 };
    int64_t                                 size{ 0 };
    std::vector<SpineEmitCTensorAllocation> tensors;
};

/// Explicit tensor source of an Init call. Geometry and call order remain in
/// the lowered IR; allocation and view offsets come from bufferization. A
/// prepared shape alias uses its proven-equivalent origin producer slot so
/// current-IR statement completion can be checked without another ABI field.
struct SpineEmitCInitSourceBinding {
    int64_t read_arg_index{ -1 };
    std::string tensor_name;
    int64_t external_index{ -1 };
    int64_t constant_index{ -1 };
};

/// One tensor output of an Init call. Bindings follow lexical call order and
/// tensor-valued write_args order; each carries the call's complete source list.
struct SpineEmitCInitPackBinding {
    int64_t     constant_index{ 0 };
    int64_t     capacity_bytes{ 0 };
    std::vector<SpineEmitCInitSourceBinding> sources;
    std::string output_name;
};

/// One DDR output tensor the generated forward body dumps between groups, when
/// `enable_group_dump` is set. `tensor_slot` resolves through the slot->ref map
/// to the buffer pointer expression; `numel`/`elem_bytes` size the byte copy.
struct SpineEmitCGroupDumpTensor {
    int64_t     tensor_slot{ 0 };
    std::string name;
    int64_t     numel{ 0 };
    int64_t     elem_bytes{ 0 };
    std::vector<int64_t> shape;
    std::vector<int64_t> strides_elements;
};

/// The dump targets of one group. The codegen renders a `spe_dump_group` call
/// into one `dump_tensor_fn` invocation per entry (the host hook passed on the
/// runtime struct).
struct SpineEmitCGroupDump {
    int64_t                               group_index{ 0 };
    std::vector<SpineEmitCGroupDumpTensor> tensors;
};

/// The generated translation unit, split into the three files the host compiler
/// is handed: one header holding every definition both sources share, and two
/// sources that do not reference each other.
///
/// The split exists because the two sources are not the same kind of code and do
/// not have to be compiled the same way. `SpineTileCompilerInit_<hex>` packs the
/// constant arena; it runs once, on the host's GP cores, before any tile does.
/// `SpineTileCompilerForwardPrepare_<hex>` and `SpineTileCompilerForward_<hex>`
/// run the model, on the CC cores, once per shape and once per launch. A caller
/// may therefore compile the Init source with one toolchain and the Forward
/// sources with another, and an EPC bundle -- which never calls Init, because
/// its weights are already packed -- can drop the Init DSO entirely.
///
/// The names are the ones the sources use: each source includes `header_name`,
/// so whatever writes the files must write the header under exactly that name,
/// next to the sources.
struct SpineEmitCUnit {
    std::string header_name;
    std::string header;
    std::string init_source;
    std::string forward_source;
};

/// Everything needed to emit one translation unit.
struct SpineEmitCRequest {
    uint64_t                               region_id{ 0 };  // hex id namespacing all generated symbols
    uint32_t                               abi_version{ mlir::speir::kSpineCompilerRuntimeABIVersion };
    uint32_t                               grid_size{ 1 };
    uint64_t                               arch{ 0 };
    uint32_t kernel_capabilities{ NativeSpeKernelCapabilities() };
    std::optional<uint64_t> init_arch;
    int64_t                                slot_count{ 0 };
    int64_t                                constant_count{ 0 };
    int64_t                                intermediate_count{ 0 };
    int64_t                                input_tensor_count{ 0 };
    int64_t                                initializer_tensor_count{ 0 };
    int64_t                                output_tensor_count{ 0 };
    std::vector<SpineEmitCOperatorCall>    operator_calls;
    std::vector<SpineEmitCBoundaryBinding> input_bindings;
    std::vector<SpineEmitCBoundaryBinding> output_bindings;
    std::vector<SpineEmitCBoundaryAlias>   boundary_alias_bindings;
    std::vector<SpineEmitCAllocationBlock> allocation_blocks;
    std::vector<SpineEmitCAllocationBlock> constant_allocation_blocks;
    std::vector<SpineEmitCInitPackBinding> init_pack_bindings;
    std::vector<int64_t>                   argument_slots;
    // Group-boundary instrumentation (mirrors TileCompilerOption): when set,
    // the generated forward body invokes the host hooks between fusion groups
    // through the function pointers on the runtime struct.
    bool                                   enable_group_profiling{ false };
    bool                                   enable_group_dump{ false };
    std::vector<SpineEmitCGroupDump>       group_dump_plan;
};

/// Host-side configuration for BuildSpineEmitCRequest: the values the lowering
/// result alone cannot express (region id, SPMD grid, core arch, ABI version)
/// plus the boundary tensor counts (graph inputs / initializers / outputs). The
/// counts are the caller's single source of truth (graph import / runtime
/// session), never re-derived from the argument bindings.
struct SpineEmitCHostConfig {
    uint64_t region_id{ 0 };
    uint32_t grid_size{ 1 };
    uint64_t arch{ 0 };
    uint32_t kernel_capabilities{ NativeSpeKernelCapabilities() };
    std::optional<uint64_t> init_arch;
    uint32_t abi_version{ mlir::speir::kSpineCompilerRuntimeABIVersion };
    int64_t  input_tensor_count{ 0 };
    int64_t  initializer_tensor_count{ 0 };
    int64_t  output_tensor_count{ 0 };
    bool     enable_group_profiling{ false };
    bool     enable_group_dump{ false };
};

/// Build the plain-data EmitC request from a lowering result + host config. This
/// is the single source of truth for translating lowering metadata (argument
/// roles, init packs, split aliases) into the slot/binding/block layout the
/// codegen consumes — the production dispatch and the lowering test both call
/// it, so the two never diverge on role handling (an initializer that reaches
/// the forward function fails loud; a packed weight is internal, never a graph
/// input).
SpineEmitCRequest BuildSpineEmitCRequest(const hlir::framework::TileCompilerLowerResult & lowered,
                                         const SpineEmitCHostConfig & config);

/// Format a region id as the 16-digit hex suffix used in generated symbol names.
std::string SpineEmitCHexId(uint64_t region_id);

/// CodeGenC variant that emits the spert 3-entry-point ABI (ABIVersion / Init /
/// ForwardPrepare / Forward) wrapping the CINN-lowered compute body, instead of
/// the cinn_buffer_t / cinn_pod_value_t runtime ABI produced by CodeGenC.
class CodeGenCSpine : public CodeGenC {
  public:
    explicit CodeGenCSpine(Target target) : CodeGenC(target) {}

    /// Emit the 3-entry-point spert ABI for `module` as the three files of a
    /// SpineEmitCUnit. `request` carries the slot/binding/block layout (built by
    /// BuildSpineEmitCRequest) and the host config (region id, grid, arch). The
    /// host sets the runtime struct's stream and calls Forward, which launches an
    /// spert grid and runs the compute body.
    SpineEmitCUnit CompileSpine(const ir::Module & module, const SpineEmitCRequest & request);

  protected:
    void Visit(const ir::_LoweredFunc_ * op) override;
    // Translate the SPMD-specific nodes inserted by the lowering passes:
    //   spert_sync intrinsic Call -> ctx->sync()
    //   Alloc (temp buffer)       -> pointer into ctx->shared_buffer()
    void Visit(const ir::Call * op) override;
    void Visit(const ir::_Tensor_ * op) override;
    void VisitStmt(const ir::stmt::Evaluate & stmt) override;
    void Visit(const ir::Block * op) override;
    void VisitBlock(const ir::stmt::BlockRef & block) override;
    void Visit(const ir::Alloc * op) override;
    // Half constants use spine-kernel's `_spe_fp16_` (constructible from
    // float/double) instead of cinn::common::float16, which the generated
    // source does not provide.
    void Visit(const ir::IntImm * op) override;
    void Visit(const ir::UIntImm * op) override;
    void Visit(const ir::FloatImm * op) override;
    // Casts into `_spe_fp16_` go through `(float)` first so an integer source
    // does not hit the float/double/int32/int64 constructor overload set.
    void Visit(const ir::Cast * op) override;
    void Visit(const ir::Load * op) override;
    void Visit(const ir::_Var_ * op) override;
    void PrintTensorAddress(const ir::_Tensor_ * tensor) override;

    const std::string * ForwardTensorExpression(const ir::_Tensor_ * tensor) const;

    // --- spe kernel emission (modular: one emitter per kernel family) ---
    //
    // PrintSpeKernelCall parses the common `spe.*` attributes once into a
    // SpeKernelCall and dispatches on `spe.kernel` to the matching emitter. Each
    // emitter is a private method so it can append to `str_`, indent via
    // DoIndent/IncIndent, emit sub-expressions via IrPrinter::Visit, and touch
    // the per-call id counter (unary_config_id_).
    struct SpeKernelCall {
        std::string      kernel;
        const ir::Call * op{ nullptr };
    };
    void PrintSpeKernelCall(const ir::Call * op);

    // A statement-position expression inside an expr-form ir::Block: the
    // epilogue declarators (make_epilogue / epilogue_update in statement
    // position) expand to their struct-declaration sequence here, while an
    // argument-position reference keeps the `&name` expression form.
    void EmitBlockStatement(const ir::Expr & stmt);

    // Structural SPE renderer: registry selects namespace/template metadata;
    // lowering-owned read_args are rendered in their stored order.
    void EmitSpeKernel(const SpeKernelCall & c);
    void EmitUnaryConfigExpression(const ir::Call * op);
    void EmitEpilogueStatement(const ir::Call * op);
    std::string EpilogueName(const ir::Call * op) const;
    void        EmitMemrefStatement(const ir::Call * op);
    void        EmitMemrefMetadata(const ir::Expr & value);
    void        EmitTensorDescriptor(const ir::Call * op, const std::string & name, bool metadata_only);
    void        EmitOperatorExpression(const ir::Call * op);
    void        ValidateMemrefReference(const ir::Call * op) const;
    // One site's metadata-only descriptor chain plus its Prepare call, emitted
    // into the generated ForwardPrepare. Every descriptor base is nullptr: the
    // Prepare entry point runs before any storage is bound and has no storage
    // expression in scope, so the operator can only ever see metadata there.
    void EmitOperatorPrepare(const ir::Call * op);
    void EmitPrepareMemref(const ir::Call * memref, const std::string & local_name);

    struct MemrefEmission {
        const ir::Call * call;
        int              scope_depth;
    };

    std::unordered_map<std::string, MemrefEmission> emitted_memrefs_;
    std::unordered_set<std::string>                 memref_local_names_;
    int                                             memref_scope_depth_{ 0 };
    // Whole-operator call sites, indexed by the ordinal the lowering assigned
    // (dense: a hole is a compile error). Built from the Forward bodies, which
    // are the only functions the emitter walks, so the table size is exactly the
    // number of emitted sites.
    std::vector<const ir::Call *>   operator_sites_;
    // Each site may be emitted once; a second emission would hand two different
    // slots to one call site (or make the table size disagree with the sites).
    std::unordered_set<const ir::Call *> emitted_operator_sites_;
    // Prepare-side descriptor names are separate from the Forward chain: both
    // functions declare the same views, in their own scopes.
    std::unordered_set<std::string> prepare_memref_names_;

    std::vector<int64_t> argument_slots_;
    // The SPMD tile loop var name, set during Visit(_LoweredFunc_). The
    // group-boundary instrumentation wraps its ABI calls in `if (<var> == 0)`
    // so only tile 0 records profile stamps and dumps the DDR outputs.
    std::string tile_loop_var_name_;
    // Group dump plan (mirrors request.group_dump_plan), set in CompileSpine so
    // Visit(Call) can resolve a spe_dump_group intrinsic to its output tensors.
    std::vector<SpineEmitCGroupDump> group_dump_plan_;
    // tensor_slot -> host-side reference expression for that slot's buffer.
    // constant/intermediate slots resolve to the context's executor-owned
    // `constant_buffer[]` / `intermediate_buffer[]`; the launch lambda captures
    // only the two table addresses. Input/output slots resolve
    // to `inputs[]` / `outputs[]`, which the lambda captures by value.
    std::unordered_map<int64_t, std::string> slot_refs_;

    struct ForwardTensorBinding {
        common::Type dtype;
        std::string  expression;
    };

    // Forward arguments are resolved at use sites, never preloaded into
    // function-wide pointer locals. Scratch pointers keep their local scopes.
    std::unordered_map<std::string, ForwardTensorBinding> forward_tensor_exprs_;
    SpeKernelTarget                                       arch_{};
    // Local name emitted by the current call's unary config (kConfigCall renders
    // "&" + this, or "nullptr" when absent). Reset per call.
    std::string unary_config_local_;
    // During spine_init emission, map lowered tensor tokens to the generated
    // `weights[]`/`packed_*` pointer expressions. Forward uses its separate map.
    std::unordered_map<std::string, std::string> init_tensor_exprs_;
    std::unordered_set<std::string> emitted_epilogue_names_;
    /// (fill value, dtype token) -> prologue constant index: one static
    /// constant per pair, declared next to kSpinePackPadZero.
    std::map<std::pair<float, std::string>, std::size_t> fill_values_;
    // Monotonic id for per-call `spe_unary_config` locals (parameterized unary);
    // reset per CompileSpine so each emitted function starts at 0.
    int unary_config_id_ = 0;
};

}  // namespace backends
}  // namespace cinn
