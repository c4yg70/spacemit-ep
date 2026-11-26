# MLIR graph backend

`SpineMlirGraphExecutor` derives directly from `framework::SpineGraphExecutor`.
It owns the complete semantic `SpineGraph`, the loaded JIT module and backend
runtime resources. The constructor takes a graph ownership handle,
`framework::SpineExecutorOptions`, and `SpineMlirExecutorOptions` for EPC export.
Initializer bytes are borrowed directly from
the owned graph, whose immutable payloads are shared by graph copies.

The frontend binds graph inputs, calls `Compile()` to infer outputs, binds output
buffers and calls `Predict()`. Compilation is deferred until runtime input
metadata is available. Pure shape inference updates semantic tensor metadata;
it does not construct executable operators. Changing an input signature or an
inferred intermediate/output shape rebuilds the static JIT module. Boundary
argument ordering follows the executor's ordered inputs and outputs.

`SpineMlirBuilder::BuildModule()` writes `ConstantIndexMap` directly. Constants
are materialized through `tensor_ext.assume_const` and bound from immutable
initializer payloads once for each loaded module. All registered per-node
lowerings live alongside the builder and use `MlirNodeAttributes` for semantic
attributes.

Scalar Gather with an immutable INT32 or INT64 index normalizes negative
indices against the selected dimension and emits a static rank-reducing slice
followed by an identity copy. Sigmoid emits the logistic function. Gelu emits
`0.5 * x * (1 + erf(x / sqrt(2)))` when `approximate` is omitted or `"none"`,
and the ONNX tanh approximation for `"tanh"`. Both operators widen FP16 inputs
to FP32 and round once at the output. Named depthwise Conv operations carry
the `spine_implementation = "depthwise"` marker consumed by the midend.
MatMul with a rank-2 shared weight uses a full-rank generic contraction for
all batch sizes, including singleton batches.
An immutable scalar used exclusively as a Div divisor is bound as a one-element
tensor so the midend can fuse the broadcast. Graph outputs and initializers
shared with other operands keep their ONNX rank.

Each prediction obtains a `spert::Stream` for the selected backend. The existing
`SpineMlirRuntimeContext` ABI passes `stream.raw()` (`StreamState*`) and the
thread count to generated code; the generated entry drains that stream before
returning. Its allocation handle points to `SpineMlirRuntimeResources`, whose
`SpineCompiledMemory` owns ID-cached allocations. The C symbols
`spine_alloc_with_id`, `spine_free_with_id`, `spine_malloc` and `spine_free` keep
their existing signatures. ID-based frees remain deferred until module unload.
The module is unloaded before its runtime allocations are released.

The `src/backend/mlir/` backend requires `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON`. It requires the
`thirdparty/spine-mlir` source and a matching LLVM/MLIR SDK selected through
`SPINE_MLIR_LLVM_DIR`; external spine-mlir builds can use the existing
`SPINE_MLIR_EXTERNAL_BUILD` option. The target remains `spine_mlir_impl` and
`spine_link_mlir()` supplies the final shared library's MLIR dependencies.

JIT tools and pipelines retain the `SPACEMIT_EP_MLIR_*` environment options from
`spine_mlir_env.h`. Artifacts use `SPACEMIT_EP_MLIR_CACHE_DIR` when set, otherwise
a `spacemit_ep_mlir_modules` directory below the runtime filesystem temporary
directory. Every rebuilt module has a distinct symbol and artifact filename.

`epc_cli --backend spine_mlir` exports one static graph as a standalone EPC bundle.
Provide host builds of
`spine-graph-opt`, `mlir-translate`, and `llc` and a RISC-V C++ toolchain.
`llc` emits the RISC-V object directly. The C++ toolchain compiles the EPC
shim and links it with that object and the target core library.
Installed kits carry the text tools under `tools/spine_mlir/bin`, and the
backend resolves them relative to its own library location. `PATH` and the
`SPACEMIT_EP_MLIR_GRAPH_OPT`, `SPACEMIT_EP_MLIR_TRANSLATE`,
and `SPACEMIT_EP_MLIR_LLC` variables override
that lookup.
The device C++ compiler is shared with TileCompiler through the
`SPACEMIT_EPC_DEVICE_CXX` provider option (its environment variable as
fallback); the target ISA override `SPACEMIT_EPC_DEVICE_MARCH` is also
honored — the default `rv64gcv` applies when it is unset.
K3 EPC exports using the base pipeline enable the exact FP16 GELU lookup
table when the selected `spine-graph-opt` supports it. The compiler builds the
table at model initialization and shares it across matching GELU operations.
Older compiler builds evaluate the same erf formula directly.
Select the kit containing the RISC-V core and the matching MLIR ABI headers
with the `SPACEMIT_EPC_DEVICE_CCPKG_DIR` provider option (via
`--options`). This takes precedence over the environment variable and
installation-relative lookup.
