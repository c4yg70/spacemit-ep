# SpacemiT EP Plugin Developer Guide

This guide describes how to extend the SpacemiT execution provider (EP) with
custom operators packaged as a standalone shared library (`.so`). A plugin is
built against a single public header and the installed EP library; it requires
no changes to, or recompilation of, the EP itself.

## Table of contents

1. [Overview](#1-overview)
2. [The two registration tracks](#2-the-two-registration-tracks)
3. [Public API reference](#3-public-api-reference)
4. [Building a standalone plugin](#4-building-a-standalone-plugin)
5. [Registering custom op schemas](#5-registering-custom-op-schemas)
6. [Loading a plugin](#6-loading-a-plugin)
7. [Worked examples](#7-worked-examples)
8. [Operator lifecycle](#8-operator-lifecycle)
9. [FAQ](#9-faq)

---

## 1. Overview

The plugin system lets you provide operator implementations that the EP loads at
runtime. A plugin includes `spacemit_ep_plugin.h`, which includes `spacemit_ep_core.h`, and
links the EP shared library so its symbols resolve when the EP `dlopen`s it.

| Aspect | Built into the EP | Plugin |
|--------|-------------------|--------|
| Deployment | Recompile the EP | Drop in a `.so` |
| Versioning | Coupled to the EP | Independent, ABI-checked |
| Symbol isolation | None | Hidden visibility, two exported entry points |
| Build dependency | Full EP source tree | Plugin/core public headers + the EP `.so` |

Every plugin exposes two `extern "C"` entry points (generated for you by macros):

- `SpacemitPluginGetAbiVersion()` / `SpacemitPluginGetMetadata()` — version and
  metadata, checked by the loader.
- `SpacemitPluginInit(PluginRegistrar*)` — registers the plugin's operators.

---

## 2. The two registration tracks

A plugin operator is always a subclass of `SpineCustomOperator`, but there are
two ways to register it, depending on whether you are *replacing the compute* of
an existing EP operator or *adding a brand-new* one.

### Track 1 — `AddOperator` (custom op)

```cpp
registrar->AddOperator<MyOp>("MyOpType", "my.domain");
```

- The op type **must not** collide with an EP built-in.
- The plugin owns the full operator: `Compile`, `ReCompile` (shape inference and
  `SetOutputTensorInfo`), `KernelDispatch`, and either a `SpineCustomDispatch` or
  a `Predict()` fallback.
- There is no built-in to fall back to — if the installed dispatch declines
  (`Support()` returns false), execution falls through to `Predict()`.

### Track 2 — `AddDispatch` (dispatch overlay)

```cpp
registrar->AddDispatch<MyOp>("LayerNormalization");
```

- The op type **must** match an existing EP built-in.
- The plugin provides compute only. The EP built-in operator still performs
  shape inference and output allocation, so `ReCompile` is **not** called.
- Implement `Compile` and `KernelDispatch`. If your `SpineCustomDispatch`
  declines via `Support()`, the EP keeps its own built-in dispatch — a clean
  fallback for unsupported dtypes or shapes.

`AddDispatch` overlays are governed by `SpineDispatchOverlayManager`, which the
EP consults when creating operators; a `PluginOperatorBridge` adapts your
`SpineCustomOperator` to the EP's internal operator interface either way.

---

## 3. Public API reference

Plugin classes live in namespace `spacemit::plugin` and are declared in
`spacemit_ep_plugin.h`. Tensor dtype APIs use `spacemit::core::SpineDType`,
declared in `spacemit_ep_core.h`; the old `spacemit::plugin::DataType` enum is removed.
Use names such as `SpineDType::kFloat32`, `kFloat16` and `kInt8`. Existing core
dtype values 1..8 are preserved; plugin-only type names are appended. Enum
membership does not imply backend support: unsupported output types, including
BF16, are rejected by `SetOutputTensorInfo`. `DataTypeByteSize` returns 0 for
undefined, unknown or variable-width string types.

The plugin ABI version is **2**. Rebuild plugins against these headers; the
loader rejects ABI 1 because its dtype numbers and C++ signatures differ.

The public header also keeps its internal bridge/registry friend declarations
inside `spacemit::plugin`; including it does not declare an `onnxruntime`
namespace or require ORT headers. Bridge, registry and loader implementations
use that same plugin namespace. This namespace cleanup preserves the public
ABI 2 class layouts and entry points.

### `SpineCustomOperator`

The base class for every plugin operator.

| Method | Required | Purpose |
|--------|----------|---------|
| `Compile(ctx)` | yes (pure virtual) | One-time init; read attributes. |
| `ReCompile(ctx)` | Track 1 only | Shape inference; **must** call `ctx.SetOutputTensorInfo()` per output. No-op for Track 2. |
| `KernelDispatch(ctx)` | yes (pure virtual) | Choose the compute strategy; typically build a `SpineCustomDispatch` and install it via `ctx.SetCustomDispatch()`. |
| `Predict(ctx)` | optional | Single-threaded fallback when no dispatch is installed. |
| `CheckCapability(node, graph)` | optional | Return `{supported, score 0–100}` to claim a node. Default: `{true, 100}`. |

### `SpineCustomDispatch`

The compute kernel, invoked once per EP-assigned thread grain.

| Method | Required | Purpose |
|--------|----------|---------|
| `operator()(ctx)` | yes (pure virtual) | Execute one thread's slice. Use `ctx.GetThreadIndex()` / `GetThreadCount()` to partition work. |
| `Dispatch(ctx)` | optional | Setup; called immediately by `SetCustomDispatch()`. |
| `ReDispatch(ctx)` | optional | Recompute cached, shape-dependent state on a shape change. |
| `Support(ctx)` | optional | Return false to decline installation (e.g. unsupported dtype). Receives the full `SpinePluginContext` so you can inspect tensors before committing. Default: `true`. |

`Support()` and `ReDispatch()` matter for real kernels: gate installation on the
tensor configuration you actually handle, and refresh any cached shape-derived
state (element counts, strides, factorizations) so `operator()` stays cheap. See
the EP-internal operators (`SpineCastImpl`, `SpinePadImpl`, `SpineGatherImpl`)
for the same pattern the demos mirror.

### `SpinePluginContext`

Per-call context passed to every operator/dispatch method.

| Method | Purpose |
|--------|---------|
| `GetNode()` | Node metadata (`SpinePluginNode`). |
| `GetInputTensor(i)` / `GetOutputTensor(i)` | Tensor access (`SpinePluginTensor`). |
| `SetOutputTensorInfo(i, dtype, shape)` | Set output info (Track 1 `ReCompile` only). |
| `GetInputCount()` / `GetOutputCount()` | Arity. |
| `GetThreadIndex()` / `GetThreadCount()` / `GetThreadOffset()` | EP-managed parallelism. |
| `SetCustomDispatch(dispatch)` | Install a dispatch; takes ownership. **Throws** on `nullptr`. |
| `IsValid()` | False for a default-constructed (unit-test) context. |

### `SpinePluginTensor`

`GetDataType()`, `GetShape()`, `GetData()`, `GetMutableData()`,
`GetElementCount()`, `GetByteSize()`.

### `SpinePluginNode`

`GetOpType()`, `GetDomain()`, `GetName()`, input/output type and shape getters,
and attribute readers (`GetAttributeFloat/Int/String/Ints/Floats`).

### `PluginRegistrar`

`Add<T>()` (legacy, equivalent to `AddOperator`), `AddOperator<T>()`,
`AddDispatch<T>()`, and `Count()`. Registering a duplicate `(op_type, domain)`
key within one plugin throws `std::runtime_error`.

---

## 4. Building a standalone plugin

A plugin needs only the installed EP. The reference `CMakeLists.txt` in this
directory builds `libcustom_plugin.so` from the demo sources:

```bash
cmake -S samples/plugin -B build \
  -DSPACEMIT_EP_INSTALL_DIR=/path/to/spacemit-ep-install \
  -DCMAKE_TOOLCHAIN_FILE=cmake/linux_riscv64.toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

Key points from the build template:

- `SPACEMIT_EP_INSTALL_DIR` is **required**; it provides
  `include/spacemit_ep_plugin.h`, `include/spacemit_ep_core.h` and `lib/libonnxruntime_ep_spacemit.so`.
- The plugin links `libonnxruntime_ep_spacemit.so` so its symbols resolve at `dlopen` time.
- Internal symbols are hidden (`CXX_VISIBILITY_PRESET hidden`); only the
  `extern "C"` entry points are exported.
- The product is `libcustom_plugin.so` (default `lib` prefix + `OUTPUT_NAME`).

Verify the link:

```bash
riscv64-unknown-linux-gnu-readelf -d build/libcustom_plugin.so | grep NEEDED
# should list libonnxruntime_ep_spacemit.so
```

---

## 5. Registering custom op schemas

ONNX Runtime validates the graph before the EP sees it. For **Track 1** ops in a
custom domain (e.g. `spacemit.custom`), ORT needs a schema or it rejects the
model with "is not a registered op". Provide one with `RegisterCustomOps`, the
standard ORT entry point for a custom-op library:

```cpp
extern "C" OrtStatus * ORT_API_CALL
RegisterCustomOps(OrtSessionOptions * options, const OrtApiBase * api_base) {
    const OrtApi *      api    = api_base->GetApi(ORT_API_VERSION);
    OrtCustomOpDomain * domain = nullptr;
    OrtStatus *         st     = api->CreateCustomOpDomain("spacemit.custom", &domain);
    if (st) return st;
    if ((st = api->CustomOpDomain_Add(domain, &g_qgelu_op))) return st;
    return api->AddCustomOpDomain(options, domain);
}
```

The op entries here are **schema stubs** only: they satisfy ORT's graph
validator. The actual computation is dispatched by the EP via
`SpacemitPluginInit`. `plugin_main.cc` defines a `SPACEMIT_STUB_OP` macro that
fills in a minimal `OrtCustomOp` for this purpose. Track 2 overlays reuse a
built-in op type, so they need no schema registration.

---

## 6. Loading a plugin

The same `.so` is both the EP plugin and the ORT custom-op library:

- **EP side** — set the provider option `SPACEMIT_EP_PLUGIN_LIB` to the `.so`
  path so the EP loads it and registers its operators.
- **ORT side** — pass the `.so` to `onnxruntime_perf_test` with `--R` so ORT
  calls `RegisterCustomOps` and accepts custom-domain nodes.

```bash
EP_LIB="$(pwd)/lib/libonnxruntime_ep_spacemit.so"
PLUGIN_SO="$(pwd)/build_plugin/libcustom_plugin.so"
onnxruntime_perf_test \
  model.onnx -r 1 -x 1 -S 1 -s -c 1 \
  --plugin_ep_libs "spacemit_ep|$EP_LIB" \
  --plugin_eps SpacemiTExecutionProvider \
  --plugin_ep_options "SPACEMIT_EP_PLUGIN_LIB|$PLUGIN_SO" \
  --R "$PLUGIN_SO" -I
```

For a Track 2-only model (built-in op types) the `--R` flag is unnecessary, but
it is harmless to include.

---

## 7. Worked examples

The demo sources in this directory cover both tracks.

### `gelu_op` — Track 2 dispatch overlay

`GeluOp` registers via `AddDispatch<GeluOp>("Gelu")`. It implements `Compile`
and `KernelDispatch`; computation lives in `GeluDispatch`, a
`SpineCustomDispatch` with an RVV-vectorized GELU. `Support()` claims only
FLOAT32 tensors (otherwise the EP built-in handles the node), and `ReDispatch()`
refreshes the cached element count when the shape changes. `layernorm_op`
follows the same pattern, caching the `(batch, last-axis)` factorization.

### `qgelu_op` — Track 1 custom operator

`QuantizedGELUOp` registers via
`AddOperator<QuantizedGELUOp>("QuantizedGELU", "spacemit.custom")`. It reads
quantization attributes in `Compile`, sets the INT8 output shape in `ReCompile`,
and installs `QuantizedGELUDispatch` in `KernelDispatch`. The dispatch constructor
takes the op pointer and reads quant params via accessors; `Support(ctx)` checks
the input dtype from context, and `ReDispatch()` recomputes the element count on
shape changes. Because it lives in a custom domain, `plugin_main.cc` also registers
a schema stub through `RegisterCustomOps` (see section 5).

---

## 8. Operator lifecycle

```
  EP discovers a node
        │
        ▼
  CheckCapability(node, graph)  ──not supported──▶ skip
        │ supported
        ▼
  Compile(ctx)        # one-time init
        │
        ▼
  ReCompile(ctx)      # Track 1 only; on each shape change; SetOutputTensorInfo
        │
        ▼
  KernelDispatch(ctx) # build + install SpineCustomDispatch (Support() gate)
        │
        ├─ Dispatch(ctx)    # called immediately by SetCustomDispatch()
        ├─ ReDispatch(ctx)  # on later shape changes
        │
        ▼
  operator()(ctx)     # per thread grain, each inference  (or Predict() fallback)
```

---

## 9. FAQ

**The plugin `.so` fails to load.**
Check that `SPACEMIT_EP_PLUGIN_LIB` points at the `.so`, that it links
`libonnxruntime_ep_spacemit.so` (`readelf -d ... | grep NEEDED`), and that the header used to
build it matches the EP version.

**ORT reports a custom op "is not a registered op".**
The model uses a custom domain but you didn't pass `--R <plugin.so>`, so
`RegisterCustomOps` never ran. Add the `--R` flag.

**Two plugins want the same op type.**
First-wins: the earlier-loaded plugin claims it, later ones are skipped. Load
order follows the filename sort.

**ABI version mismatch.**
Rebuild the plugin against the installed EP headers; ABI 2 is required.
`min_ep_version` is a separate compatibility check and cannot override an ABI
mismatch.
