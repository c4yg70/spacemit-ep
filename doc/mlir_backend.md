# MLIR graph backend

`SpineMlirGraphExecutor` derives directly from `framework::SpineGraphExecutor`.
It owns the complete semantic `SpineGraph`, the loaded JIT module and backend
runtime resources. The constructor takes a graph ownership handle and
`framework::SpineExecutorOptions`. Initializer bytes are borrowed directly from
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

Each prediction obtains a `spert::Stream` for the selected backend. The existing
`SpineMlirRuntimeContext` ABI passes `stream.raw()` (`StreamState*`) and the
thread count to generated code; the generated entry drains that stream before
returning. Its allocation handle points to `SpineMlirRuntimeResources`, whose
`SpineCompiledMemory` owns ID-cached allocations. The C symbols
`spine_alloc_with_id`, `spine_free_with_id`, `spine_malloc` and `spine_free` keep
their existing signatures. ID-based frees remain deferred until module unload.
The module is unloaded before its runtime allocations are released.

The `src/backend/mlir/` backend requires `SPACEMIT_EP_BUILD_WITH_MLIR=ON`. It requires the
`thirdparty/spine-mlir` source and a matching LLVM/MLIR SDK selected through
`SPINE_MLIR_LLVM_DIR`; external spine-mlir builds can use the existing
`SPINE_MLIR_EXTERNAL_BUILD` option. The target remains `spine_mlir_impl` and
`spine_link_mlir()` supplies the final shared library's MLIR dependencies.

JIT tools and pipelines retain the `SPACEMIT_EP_MLIR_*` environment options from
`spine_mlir_env.h`. Artifacts use `SPACEMIT_EP_MLIR_CACHE_DIR` when set, otherwise
a `spacemit_ep_mlir_modules` directory below the runtime filesystem temporary
directory. Every rebuilt module has a distinct symbol and artifact filename.
