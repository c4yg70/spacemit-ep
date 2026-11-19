# Dual-Track Plugin Dispatch Design

Plugin execution uses `SPACEMIT_EP_IMPL_BACKEND=default_legacy`; the PIR
`default` implementation does not install legacy plugin adapters.


This document describes how the SpacemiT execution provider (EP) integrates
plugin-provided operators through two distinct registration tracks, and how the
ownership of a plugin's compute dispatch flows through the EP at runtime. It is
written against the current implementation; file references point at the live
sources.

## 1. Motivation

A plugin operator subclasses `spacemit::plugin::SpineCustomOperator` and is
adapted to the EP's internal `SpineOperator` interface by
`spacemit::plugin::PluginOperatorBridge`
(`src/backend/default_legacy/plugin/spacemit_plugin_bridge.{h,cc}`).

The public API and legacy plugin bridge belong to `spacemit::plugin`.
The internal registry, loader and registration context belong to
`spacemit::framework`, alongside SpineGraph and the executor base in
`src/framework/`. The installed header only forward-declares the framework
registry for internal friendship; it has no engine-header dependency or
`onnxruntime` declarations. Bridge signatures explicitly qualify framework
and backend types. The loader requires plugin ABI version 3.

Capability and operator admission are supplied by the shared `spine_frontend`
target (`src/frontend/spacemit_node_capability.{h,cc}` and
`src/frontend/spacemit_op_manager.{h,cc}`). The EP installs capability adapters only for the `default_legacy` implementation.
The backend-independent `spine_framework` target contains the registry and
loader as well as the graph and executor base. It does not link the frontend
or a concrete executor. The legacy bridge and C API adaptation live
in `src/backend/default_legacy/plugin/`. Other implementations reject legacy plugin options.

The shared frontend, graph, operator, executor and plugin modules have no ORT
SDK or adapter-header dependency. ORT-specific code in
`src/frontend/onnxruntime/` uses the public SDK and the local
`onnxruntime_wraptypes.h`. Common targets do not inherit ORT include or library
search paths. ONNX protobuf types describe the engine's model format; graph
attributes and domains belong to `spine_graph.h`, padding types belong to
`utils/node_helper.h`, and allocator callbacks belong to `SpineDefaultLegacyGraphExecutor`.
`SpineDefaultLegacyGraphExecutor::Predict` returns `absl::Status`; only the ORT adapter
converts errors into `OrtStatus`.

Engine tensor metadata and plugin signatures share `DLDataType`. Node shape
queries return owned `std::vector<int64_t>` values. Context tensor queries
return a `SpineTensorDesc` with borrowed metadata for the active callback.
Full operators can set output metadata before querying the newly bound buffer.
Dispatch overlays read the native operator's live packed slots and use the
executor bindings for the other slots. Each worker has its own callback context.

`DataTypeByteSize` returns the width of supported scalar, byte-addressable
types. Output allocation checks the complete dtype against the backend's
supported types.

The two registration tracks support these use cases:

- **Track 1 — add a new operator** that the EP has no built-in for. The plugin
  owns shape inference and compute.
- **Track 2 — replace the compute of an existing built-in** without touching the
  EP's shape inference, memory planning, or graph optimization. The plugin
  supplies only a dispatch, with the native dispatch as a fallback.

The registration API expresses the choice directly:

```cpp
registrar->AddOperator<MyOp>("MyOpType", "my.domain");  // Track 1
registrar->AddDispatch<MyOp>("LayerNormalization");     // Track 2
```

`PluginOperatorKind` (`include/spacemit_ep_plugin.h`) tags each registration as
`FullOperator` or `DispatchOnly`.

## 2. Registration

`spacemit::framework::PluginRegistry` (`src/framework/spacemit_plugin_registry.*`) owns registration
records and registrar contexts. The EP reads a snapshot, installs frontend
capability adapters, and invokes `RegisterDefaultLegacyPluginOperators()` to install
legacy factories/overlays. Registry code does not access either manager.
Executors and both manager adapters are destroyed/unregistered before the
loader unloads the plugin library.

### Track 1 — `FullOperator`

- Rejected if the op type collides with a built-in
  (`SpineOperatorManager::HasOperator`), because the EP would not know which to
  pick.
- A `PluginCapabilityBridge` (wrapping the plugin's `CheckCapability`) is
  registered with `SpineOpManager` so the EP's `GetCapability` can claim the
  node.
- A factory producing a `FullOperator` `PluginOperatorBridge` is registered with
  `SpineOperatorManager` under both the fully-qualified `domain.op_type` and the
  bare `op_type`.

### Track 2 — `DispatchOnly`

- Rejected if the op type does **not** match a built-in — an overlay needs a
  native operator to attach to.
- The factory is registered only with `SpineDispatchOverlayManager`
  (`src/backend/default_legacy/spine_dispatch_overlay_manager.{h,cc}`), keyed by op type. It is
  **not** registered with `SpineOperatorManager`; the native operator remains the
  one the EP creates.

## 3. Operator creation and the Track 2 overlay hook

`SpineDefaultLegacyGraphExecutor` creates one operator per node
(`src/backend/default_legacy/spine_default_legacy_graph_executor.cc`):

1. `SpineOperatorManager::CreateOperator` builds the operator. For a Track 1 op
   this is the `PluginOperatorBridge`; for everything else it is the built-in.
2. Immediately after, the **Track 2 overlay hook**
   (`spine_default_legacy_graph_executor.cc`) consults
   `SpineDispatchOverlayManager::HasOverlay(node.OpType())`. If an overlay
   exists:
   - It creates a `DispatchOnly` `PluginOperatorBridge` (which runs `Compile`
     and `KernelDispatch`, installing the plugin dispatch).
   - It calls `plugin_op->ReleaseComputeDispatch()` and transfers that dispatch
     into the native operator via `SetComputeDispatch`.
   - The plugin bridge itself is kept alive by the native operator through
     `AdoptDispatchPlugin(std::move(plugin_op))`, because the dispatch holds a
     back-pointer to the bridge.
3. If no overlay applied, the native operator's own `KernelDispatch` runs.

The net effect for Track 2: the native operator stays responsible for shapes and
memory; only its compute dispatch is swapped for the plugin's.

## 4. Dispatch ownership model

The dispatch the plugin author writes is a
`spacemit::plugin::SpineCustomDispatch`. Ownership is precise and one-directional:

1. In `KernelDispatch`, the plugin builds a `SpineCustomDispatch` and calls
   `ctx.SetCustomDispatch(dispatch)` (`src/backend/default_legacy/plugin/spacemit_plugin_c_api.cc:315`).
   That method runs `dispatch->Dispatch(ctx)` immediately and stores it in
   `PluginOperatorBridge::custom_dispatch_` (a `std::unique_ptr`). Passing
   `nullptr` throws `std::invalid_argument`.
2. The bridge's `KernelDispatch` (`spacemit_plugin_bridge.cc:180`) then installs
   a `PluginPredictDispatch` as the operator's `SpineComputeDispatch` and sets
   `custom_dispatch_->internal_ptr_` to it, so the plugin dispatch can reach
   EP-internal state if needed.
3. At compute time `PluginPredictDispatch::operator()` forwards to
   `(*custom_dispatch_)(ctx)` if a custom dispatch was installed, otherwise it
   calls the user operator's `Predict()` (`spacemit_plugin_bridge.cc:28`).

`SpineCustomDispatch` therefore has a single owner — the `PluginOperatorBridge`
— and the EP only ever holds a non-owning `PluginPredictDispatch` adapter that
points back at the bridge.

## 5. `Support()` and `ReDispatch()`

The EP's `PluginPredictDispatch` forwards two hooks to the installed custom
dispatch (`spacemit_plugin_bridge.cc:46`, `:52`):

- `Support(SpineCustomOperator*)` — returns whether the custom dispatch can
  handle the current operator state. When it returns false the EP keeps the
  native dispatch (Track 2) or falls back to `Predict()` (Track 1). Plugins also
  call `Support()` directly in their own `KernelDispatch` to decide whether to
  install the dispatch at all.
- `ReDispatch(SpinePluginContext&)` — invoked on shape changes, via
  `SpineOperator::KernelReDispatch` → `SpineDefaultLegacyGraphExecutor::ReCompile`
  (`src/backend/default_legacy/spine_operator.cc:254`, `spine_default_legacy_graph_executor.cc`). Plugins
  recompute cached, shape-derived state here.

The demo operators (`samples/plugin/`) implement both to mirror the EP-internal
convention used by operators such as `SpineCastImpl` and `SpineGatherImpl`.

## 6. Lifecycle summary

```
EP registration snapshot
   ├─ FullOperator  → SpineOpManager (capability) + SpineOperatorManager (factory)
   └─ DispatchOnly  → SpineDispatchOverlayManager (factory)

per node:
   CreateOperator
     ├─ Track 1: bridge IS the operator (Compile → ReCompile → KernelDispatch)
     └─ Track 2: built-in operator created, then overlay hook swaps in the
                 plugin dispatch (Compile → KernelDispatch; native does shapes)

per inference:
   PluginPredictDispatch::operator()  → custom_dispatch_(ctx)  or  Predict(ctx)

on shape change:
   ReCompile → KernelReDispatch → PluginPredictDispatch::ReDispatch → custom_dispatch_->ReDispatch(ctx)
```

## 7. Key source references

| Concern | File |
|---------|------|
| Public plugin API | `include/spacemit_ep_plugin.h` |
| Operator/dispatch bridge | `src/backend/default_legacy/plugin/spacemit_plugin_bridge.{h,cc}` |
| C-API context methods (`SetCustomDispatch`) | `src/backend/default_legacy/plugin/spacemit_plugin_c_api.cc` |
| Track 2 overlay registry | `src/backend/default_legacy/spine_dispatch_overlay_manager.{h,cc}` |
| Operator creation + overlay hook | `src/backend/default_legacy/spine_default_legacy_graph_executor.cc` |
| `RegisterToEP` routing | `src/backend/default_legacy/plugin/spacemit_plugin_bridge.cc` |
