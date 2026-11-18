# Plugin vs Built-in Dispatch Overlap Analysis

Plugin execution uses `SPACEMIT_EP_IMPL_BACKEND=default_legacy`; the PIR
`default` implementation does not install legacy plugin adapters.


This note analyzes how plugin operators and EP built-in operators coexist: when
they overlap, how the EP resolves an op type to a single implementation, and
where a plugin's compute path diverges from or rejoins the built-in path. It is
written against the current implementation.

## 1. Two registries, two timelines

Built-in operators register **before `main()`** through the
`ADD_SPINE_OPERATOR_IMPL` macro (`src/backend/default_legacy/spine_operator.h:275`), which uses
`__attribute__((constructor, used))` (`SPINE_OPERATOR_CLS_CONSTRUCTOR`,
`spine_operator.h:273`) to populate `SpineOperatorManager`'s creator map at load
time.

Plugin operators register **during EP construction**. When
`SpacemitEp` is built with a non-empty plugin path, it calls
`LoadPluginLibrary` for each `.so`, then
`PluginRegistry::Instance().RegisterToEP(op_manager_)`
(`src/frontend/onnxruntime/spacemit_ep.cc`). Plugins are therefore always
registered after all built-ins exist, which lets `RegisterToEP` validate each
registration against the built-in set.

## 2. The overlap question

The two tracks deliberately occupy **non-overlapping** op-type spaces, enforced
at registration time in `RegisterToEP`
(`src/backend/default_legacy/plugin/spacemit_plugin_bridge.cc:310`):

- **Track 1 (`AddOperator`)** throws if `SpineOperatorManager::HasOperator(op_type)`
  is already true. A new op may not shadow a built-in.
- **Track 2 (`AddDispatch`)** throws if `HasOperator(op_type)` is false. An
  overlay must target an existing built-in.

So an op type is resolved unambiguously: a custom type maps to exactly one
plugin operator; a built-in type maps to the built-in operator, optionally with
an overlaid plugin dispatch. There is no "two operators claim the same type"
case to arbitrate at execution time.

## 3. Where the paths overlap at runtime

The only point where a plugin and a built-in share an operator instance is the
**Track 2 overlay hook** in `SpineDefaultLegacyGraphExecutor`
(`src/backend/default_legacy/spine_default_legacy_graph_executor.cc:586`). After the built-in operator is
created, the executor checks `SpineDispatchOverlayManager::HasOverlay(op_type)`.
On a hit it:

1. Creates a `DispatchOnly` `PluginOperatorBridge`, which runs the plugin's
   `Compile` + `KernelDispatch` and installs a `SpineCustomDispatch`.
2. Moves that dispatch into the **built-in** operator via
   `SetComputeDispatch(plugin_op->ReleaseComputeDispatch())`.
3. Keeps the plugin bridge alive inside the built-in operator with
   `AdoptDispatchPlugin`, because the dispatch back-references the bridge.

The built-in operator keeps ownership of shape inference, memory planning, and
graph-optimization participation; only its compute kernel is replaced. This is
the overlap: shared operator, native shapes, plugin compute.

## 4. Fallback semantics

The overlap is designed to degrade safely:

- **Track 2:** if the plugin dispatch's `Support()` returns false (forwarded by
  `PluginPredictDispatch::Support`, `spacemit_plugin_bridge.cc:52`), the EP keeps
  the native dispatch. A plugin that only handles, say, FLOAT32 simply declines
  other dtypes and the built-in kernel runs. The demo `GeluOp` / `LayerNormOp`
  show this gating.
- **Track 1:** there is no built-in to fall back to. If no custom dispatch is
  installed, `PluginPredictDispatch::operator()` calls the user operator's
  `Predict()` directly (`spacemit_plugin_bridge.cc:28`).

## 5. Capability matching

For Track 1, node selection goes through capability matching. `RegisterToEP`
wraps the plugin's `CheckCapability` in a `PluginCapabilityBridge` and registers
it with `SpineOpManager` (`spacemit_plugin_bridge.cc:350`). The plugin returns
`{supported, score}` and the EP uses that to decide whether to claim the node
during `GetCapability`. Track 2 needs no capability matching — the built-in
already claims the node, and the overlay attaches afterward.

## 6. Domain handling

Track 1 registers under both `domain.op_type` and the bare `op_type`
(`spacemit_plugin_bridge.cc:358`), so custom-domain ops (e.g.
`spacemit.custom.QuantizedGELU`) resolve whether the lookup is qualified or not.
ORT additionally needs a schema for custom-domain nodes to pass graph
validation; the plugin supplies one through `RegisterCustomOps` (see
`samples/plugin/PLUGIN.md`). Track 2 reuses a built-in (default-domain) type and
needs no schema.

## 7. Performance path

Once installed, a Track 2 plugin dispatch sits exactly where the native dispatch
would: the operator's `SpineComputeDispatch` slot. The EP's tiling/threading
calls `PluginPredictDispatch::operator()` per grain, which forwards to the
plugin's `operator()(ctx)`. There is one extra indirection (the adapter), but no
duplicated shape inference or memory work — those stay on the native operator.
`ReDispatch()` is forwarded only on shape changes
(`src/backend/default_legacy/spine_operator.cc:254`), keeping the steady-state path lean.

## 8. Summary

| Question | Resolution |
|----------|------------|
| Can a plugin shadow a built-in op type? | No — Track 1 rejects existing types. |
| Can a plugin replace a built-in's compute? | Yes — Track 2 overlays the dispatch. |
| Who owns shapes/memory for an overlay? | The native operator. |
| What happens when a plugin can't handle a tensor? | Track 2 keeps the native dispatch; Track 1 falls back to `Predict()`. |
| When are two implementations both live? | Only Track 2, sharing one operator: native shapes + plugin compute. |
