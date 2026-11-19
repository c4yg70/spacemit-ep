# Tile compiler maintenance guide

This directory documents current compiler contracts, runtime interfaces and the
maintained model catalog. Update the owning contract when implementation changes.
Keep temporary plans, reviews, debug logs and experiment reports in
`.agents/workspace/`; Git history retains removed historical documentation.

## Compiler contracts

| Topic | Maintained document |
| --- | --- |
| Frontend import, canonicalization and logical ranks | [Frontend canonicalization](frontend_canonicalization.md) |
| Quantization representation before grouping | [QDQ representation](qdq_representation.md) |
| Executable quantization semantics | [QDQ lowering](qdq_lowering.md) |
| Per-operation lowering and operand contracts | [Operator strategies](op_strategy.md) |
| Tile plans, logical shapes and group windows | [Tile geometry](tile_geometry.md) |
| SPMD access, halo and output ownership | [SPMD halo rules](spmd_halo_rules.md) |
| Physical views, offsets and invocation binding | [Storage coordinates](tile_tensor_offset_model.md) |
| Buffers, allocation, synchronization and generated units | [Bufferization](bufferization.md) |
| Fusion search, tile candidates and group costs | [Fusion and tile strategy](fusion_tile_strategy_search.md) |
| TCM capacity, lifetime and scheduling budgets | [TCM budget](tcm_budget_fusion_schedule.md) |
| Tile-body ordering, macro steps and replay | [Loop scheduling](loop_schedule.md) |
| Scalar expression reuse and evaluation scope | [Scalar sharing](tile_scalar_sharing.md) |
| Whole-operator calls and prepared contexts | [Whole operators](operator_call.md) |
| Kernel ABI and emitted call contracts | [SPE kernel ABI](spe_kernel.md) |

Read frontend/representation documents before changing import or optimization;
read geometry, storage and budget documents together before changing tiling.
Kernel declarations and implementations remain authoritative for ABI details.

## EPC product and model maintenance

| Topic | Maintained document |
| --- | --- |
| Bundle loading, compilation, concurrency, C/C++ and Python APIs | [EPC runtime](spine_epc_runtime.md) |
| Machine-readable bundle format | [Bundle schema](spine_epc_bundle.schema.json) |
| Supported models, hashes, validation status and performance | [Model benchmarks](model_benchmark.md) |
| Compiler/checker/ImageNet CLI and dataset contracts | [EPC tools](../../tools/README.md) |

## Source entry points

- `src/backend/tile_compiler/`: independent graph executor, compilation session and runtime.
- `src/backend/spine_compiled_memory.*`: allocation ownership shared with MLIR; callback handles remain backend-specific.
- `src/backend/spine_executor_factory.*`: fixed session-level implementation selection and `CheckAndLegalizeGraph` dispatch, without backend partitioning.
- `src/backend/tile_compiler/spine_tile_compiler_capability.*`: TileCompiler graph validation, including immutable shape/axis materialization before node checks.
- `src/paddle/cinn/hlir/dialect/operator/transforms/`: frontend and grouping passes.
- `src/paddle/cinn/hlir/framework/`: plans, windows and budget analysis.
- `src/paddle/cinn/hlir/spe/`: scheduling, storage binding and kernel lowering.
- `src/paddle/cinn/backends/codegen_c_spine_ir.cc`: emitted kernel calls.
- `tools/epc_cli/`, `src/epc_runtime/`: EPC compilation and standalone execution.

## Verification and maintenance workflows

Use [build-verify](../../.agents/skills/build-verify/SKILL.md) for build targets,
scoped tests and K3 deployment. Test cases and diagnostic switches are maintained
with their implementations under `test/backend/tile_compiler/`; list cases from the
selected test binary instead of relying on historical counts.

Use [tile-compiler-perf](../../.agents/skills/tile-compiler-perf/SKILL.md) for
regression attribution and block benchmark protocol,
[epc-model-maintenance](../../.agents/skills/epc-model-maintenance/SKILL.md) for
published bundles and performance refreshes, and
[epc_test_runner](../../.agents/skills/epc_model_checker/SKILL.md) for case
preparation and numerical checks. Record new measurements in the model catalog
with their artifact identities, rather than adding dated reports here.

## Executor boundary

Select `SPACEMIT_EP_IMPL_BACKEND=tile_compiler` as a provider option.
`SpineTileCompilerGraphExecutor` imports the entire fused SpineGraph and owns
its PIR session, JIT artifact and `SpineTileCompilerRuntime`. PIR import copies
immutable initializer bytes from SpineGraph into the session's quantization
context. Constant views borrow those bytes, and Init packs the prepared weights
into the constant arena.

The first concrete shape compiles and prepares once; changing addresses reuses
the artifact, while a subsequent shape change is rejected. Each synchronous
Predict owns a SpeRT stream and waits for its forward Future. All generated-code
allocation/profile/dump callbacks interpret the same handle as this instance's
`SpineTileCompilerRuntime`; ID buffers live until backend teardown, whereas plain
allocations are explicitly freed. Callback failure returns through the existing
ABI. Group profiling includes the replica's lane offset, and diagnostic JIT
filenames include a per-compilation sequence to avoid module-path reuse. EPC
compile-only still executes host Init and exports the unexecuted device Forward.
