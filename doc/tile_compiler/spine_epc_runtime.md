# SpineModel standalone runtime (EPC bundle)

`tile_compiler` normally compiles a region inside an onnxruntime session and
runs it through the EP. This page describes the second consumer of the same
compiled unit: a bundle written to disk by `CompileSpineModel()`, loaded and run
by a process that links neither onnxruntime nor the EP.

The x86 compile driver exports RISC-V bundles: Init runs on x86 to pack
weights, while Forward runs on K3 through `epc_model_runner`.
Native RISC-V compilation also executes a warm-up run before publishing.
Compilation success alone does not verify device numerical correctness; compare
runner outputs with an independent reference for each model being validated.
For real-input end-to-end validation, use
[`epc_imagenet_test` and `epc_test_runner`](../tools/README.md).
The checker consumes NPY case directories and compares EPC execution with ONNX
execution or optional reference outputs. ONNX uses CPU by default and enables
SpaceMIT EP with `--spacemit`. ImageNet evaluates one EPC or ONNX model per run.
These combined validation tools link EPC runtime, ORT and EP; the standalone
`epc_model_runner` retains its runtime-only deployment.

## 1. The core layer

The runtime links `libspacemit_core.so` and libdl, with a private header-only
`nlohmann/json` dependency for bundle parsing. The JSON library never enters
core. The modules both sides share live in `src/core/` and are whole-archived into that
library (`spacemit_core_common`, a static PIC archive):

| Module | Namespace | Why it is here |
| --- | --- | --- |
| `memory.{h,cc}` | `spacemit::core` | The process-wide pool. `Alloc`/`Free` are the uniform entry point for the EP, the generated code's hooks and the runtime. The header is **internal**: the allocator's public half (`SpineMemoryType`, `kSpineMemoryAlignment`, `Alloc`/`Free`) is declared in `include/spacemit_ep_core.h`, and this header re-exports it for in-tree callers. Default=0 and MMZ=2; the retired kind 1 is rejected |
| `sha256.{h,cc}` | `spacemit::core` | The bundle digests, hashed by one implementation on both sides |
| `spine_exception.h` | `spacemit::core` | `SPINE_THROW_EX` / `SPINE_EXPECT`, the single definition, so core needs only fmt |
| `cpu_utils.h`, `profiling.{h,cc}` | (global / `spacemit::core`) | Shared utilities |
| `env.h` | `spacemit::core` | Environment constants only; parsing, dump paths and affinity live in `utils/utils.{h,cc}` and are not part of the standalone core |
| `include/spacemit_ep_core.h` | `spacemit::core` | Public `SpineTensorDesc`, DLPack types, and dtype width/key helpers |
| `core.h` | — | Aggregates core memory headers; EP memory planning and compatibility helpers remain explicit consumer dependencies |

NPY tensor dumping uses `src/utils/cnpy.{h,cc}` from `spine_utils`, linked by
the graph library. It is not part of the standalone core or its JIT kit.
The Abseil-based memory planner lives in `src/core/spine_memory_planner.{h,cc}`
under `spacemit::storage`, but is still compiled into the engine's `spine_utils`
archive. It is excluded from the standalone runtime and its JIT kit.

The layer has a dependency budget that is enforced mechanically, not by
convention:

* Allowed dependencies include the C/C++ standard library, pthread/rt/atomic/dl,
  fmt, mimalloc, and `spert_objs` from `spine-runtime`.
* forbidden: onnxruntime, absl, Paddle, onnx/protobuf, glog/gflags.

To audit this boundary, inspect the runtime core includes in `src/core/` for
forbidden dependencies and includes of the engine-only planner header. Use
`nm -D -C` to inspect defined and undefined dynamic symbols in
`libspacemit_core.so`. The `-C` flag demangles C++ namespaces such as `absl::`.

### 1.1 Allocation failure is part of the contract

`Alloc` / `SpineMemoryAlloc` / `SpineMMZMemoryAlloc` are `noexcept` and report
failure by returning `nullptr`. That contract is load-bearing -- the generated
unit calls these from inside noexcept ABI hooks, where a throw becomes
`std::terminate` -- and it was not true before:

* the pool wrote its chunk header through a null pointer on exhaustion, so OOM
  was a segfault rather than a null return;
* the MMZ path threw out of a `noexcept` function;
* the size arithmetic could wrap.

All three are fixed, and `SetAllocFailureCountdownForTesting` exists so the
failure path can be reached reproducibly: requesting an enormous block is not a
reproducible way to exhaust an allocator, and "the allocation failed" is the
property under test, not the allocator's behaviour.

## 2. The bundle (schema version 1)

```text
<bundle>/
  model.so             generated Forward DSO
  model.json           structured execution manifest
  weights.safetensors  prepacked constant arena; absent with zero constants
```

Regenerate older bundles with the matching compiler. The current JSON manifest
uses schema version 1 and generated runtime ABI 1. The export and runtime
targets use nlohmann/json as a private, header-only build dependency.

`model.so` exports `SpineTileCompilerForward_<hex>` and
`SpineTileCompilerForwardPrepare_<hex>`, plus the generated ABI version symbol.
Init executes during compilation and packs the arena; its DSO is not shipped.
The runtime never reruns Init or repacks weights. See [bufferization.md](bufferization.md).

With the provider option `SPACEMIT_EP_EPC_KEEP_SOURCE=1`, the bundle
also includes the exact `model.so.cc`, `model.init.cc`, and generated shared header
used to compile the units. These are debugging artifacts, never loaded. Missing
requested sources make compilation fail before publication.

### 2.1 Structured manifest and compatibility

[spine_epc_bundle.schema.json](spine_epc_bundle.schema.json) defines the structure
for producer tooling, CI and external consumers. The runtime does not require a
JSON Schema library: it checks required/allowed keys and types, then execution
semantics. Duplicate JSON keys are rejected before constructing the object;
Raw NUL bytes and tensor names containing an escaped NUL are rejected.
JSON nesting is limited to 64 levels.

| Field | Meaning |
| --- | --- |
| `schema`, `schema_version` | `spacemit-aot-bundle`, integer `1` |
| `runtime_abi` | Integer `1`. The loader also checks the generated DSO stamp |
| `producer` | `ep_version` for diagnostics |
| `region` | `id` and generated entry-point `symbol_hex` |
| `target` | `core_arch`, `arch_info`, `grid_size`, `scratch_bytes`, array `kernel_caps`, `march` |
| `instrumentation` | Boolean `profiling` and `dump` |
| `io` | Ordered `inputs` / `outputs` descriptors: name, dtype, shape, strides, bytes |
| `weights` | Fixed file/tensor names, arena `bytes`, SHA256 of the **entire file**, including header |
| `constants` | Array of `{index, offset, bytes}` views, with offsets relative to the arena |
| `code` | Fixed filename `model.so` and its SHA256 |
| `arenas` | Per-context `forward_bytes` and `site_count` |
| `extensions` | Optional object of non-semantic annotations, accepted and ignored |

Every 64-bit integer is a canonical non-negative decimal **string**, including
sizes, dimensions, element strides, constant indices and `region.id`; `arch_info`
is a `0x` hexadecimal string. This preserves full-width values in tools whose
JSON numbers use floating point. Version, runtime ABI and grid size remain
32-bit JSON integer numbers. Safetensors' own header follows its standard numeric
encoding, independently of the manifest. The runtime bounds allocation sizes
by both `int64_t` and `size_t`, with overflow checks for geometry and tables.

Unknown keys outside the top-level `extensions` object are errors. Extensions
cannot change execution or admission and are not retained for rewriting. A new
required behavior needs a schema version change. IO array order is ABI order.
Constant indices must cover `[0, constants.size())` exactly, with no duplicate or
missing slot. Names are derived as `constant_<index>` and are not serialized.

TileCompiler exports a logical BOOL port as `uint8`, preserving the existing
ONNX CLI and bundle convention. The loader continues to recognize both
`uint8` and `bool` descriptors. External scalar and unknown-rank ports fail
export. Internal rank-zero constants remain valid in the constant arena.

The runtime recognizes `float16`, `float32`, `float64`, `int8`, `uint8`,
`int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64` and `bool`.
Each corresponds to a scalar
`DLDataType` with `lanes = 1`. Rank is derived from `shape` and must fit a
positive `int32_t`. Every extent is positive. `strides` contains canonical
row-major element strides, including singleton axes. `bytes` is the checked
product of the extents and dtype width. Each parsed input or output publishes
one `SpineTensorDesc` with CPU device 0, zero byte offset, and 64-byte alignment.
Its `mem.data` is null. The manifest owns the read-only name, shape, and
element strides for the lifetime of the loaded model. Callers copy `mem` and
bind their own buffer for each invocation.

### 2.2 Opaque safetensors arena

The [safetensors format](https://github.com/safetensors/safetensors#format)
contains an eight-byte little-endian header length N, N bytes of JSON header,
then the data buffer. Exactly one tensor, `spine.constant_arena`, has dtype `U8`,
shape `[arena_bytes]`, and data offsets `[0, arena_bytes]` relative to that buffer.
It covers the whole buffer. Internal arena holes and aliasing are preserved byte
for byte; they are not separate safetensors tensors. External tools can inspect
the container, but these are prepacked bytes, not original ONNX weight tensors.
Optional `__metadata__` contains only string hints; the runtime never uses them
for execution decisions. The manifest is the authority for the execution contract.

The writer pads the header with spaces so `8 + N` is a multiple of 4096. The
reader requires `data_start % 64 == 0` and every constant offset to be 64-byte
aligned. It validates N (maximum 1 MiB) before allocating the header, validates
U8/rank/shape/offsets, and requires `file_size - data_start == weights.bytes`.
A single tensor must cover the entire buffer; extra tensors and trailing payload
bytes are rejected. Overlapping manifest constant views remain valid.

The runtime maps the **whole file** read-only and addresses the arena at
`mapping_base + data_start`, without assuming a 4096-byte OS page size. It owns
mapping base/length separately from arena base/length and unmaps the entire file.
`copy_weights` reads only the arena into aligned model-private storage, without
requiring mmap. Both modes retain ownership during fallible validation so failure
cleans up allocated or mapped storage. Files must remain immutable while loaded.

The pointer table is rebuilt as `arena_base + constants[i].offset`, by slot index.
The writer serializes the same `SpineEmitCRequest` that produced the generated
unit; no graph reconstruction or new generated Load entry point is needed.

### 2.3 Zero constants

An empty `constants` array has no `weights` field or weights file. A non-empty
array requires a non-empty arena and a weights field. This distinguishes an absent
arena from a corrupt, empty weights file. Count comes only from array length.

### 2.4 Integrity policy and loading cost

`SpineModelOptions::weights_verification` defaults to
`SpineWeightsVerification::kVerifyFull`: verify the complete safetensors file's
SHA256 against `weights.sha256`. Explicit `kSkipWeights` skips only that digest.
Both policies always validate manifest semantics, container geometry, file length,
constant alignment and the `model.so` digest. Invalid policy enum values fail.
The manifest itself has structural/semantic validation, not a self-digest or
signature; hashes detect mismatches against the manifest, not source authenticity.

`WeightsDigestVerified()` reports successful weights verification; it is false
when skipped or when weights are absent. `SpineModel::Info()` distinguishes
`weights_digest=verified`, `skipped`, and `absent`. The runner exposes
`--no-verify-weights` for trusted immutable artifacts.

Full hashing necessarily reads the entire weight file, reducing mmap's lazy-load
benefit. Container conversion alone promises no loading speedup. Skipping the
weights digest can reduce load work but gives up that integrity check and may
move page faults to the first Forward. It does not change arithmetic or packing.

## 3. Sharing and execution

Independent processes can load the same bundle and run it through their own
sessions. Within each process, threads may share the immutable `SpineModel`.
Each caller creates its own `SpineRunContext`, which owns the writable state
for a run.

| Resource | Owner | Note |
| --- | --- | --- |
| Manifest, IO descriptors, backend handle | `SpineModel` | read-only after Load |
| `weights.safetensors` mapping and the constant arena | `SpineModel` | read-only, `PROT_READ` by default |
| Constant pointer table | `SpineModel` | borrows the mapping; never copied per run |
| `model.so` handle and its three symbols | `SpineModel` | last shared reference closes them |
| Runtime context, intermediate arena and pointer table | `SpineRunContext` | ForwardPrepare allocates them per context |
| Whole-operator site table | `SpineRunContext` | Init would have built it; skipping Init moves it here |
| id-keyed and plain allocation ledgers | `SpineRunContext` | two ledgers, two lifecycles |

The model state stays alive as long as a run context uses it.

### 3.1 Run contexts

Use each `SpineRunContext` from one caller at a time. Each `Run` acquires a
spert stream and checks that its worker count matches the compiled `grid_size`
before launching.

### 3.2 Ownership and teardown

Skipping Init moves three responsibilities to the host. Each has exactly one
owner:

* the **constant pointer table** is published by `Load` and borrowed by every
  context;
* the **whole-operator site table** is allocated and zeroed by each context
  before `ForwardPrepare`, because each site's Prepare uses "slot is null" to
  decide whether to build its context -- an unzeroed table would send operators
  off with garbage pointers;
* the **release of the per-site operator contexts** happens when the context is
  destroyed, mirroring what generated Init does on the EP path.

The two ABI allocation families keep separate ledgers. A block from
`alloc_with_id_fn` is reused by id and released by the id table's teardown; a
block from `alloc_fn` is tracked in its own ledger and released by whoever owns
it. Merging them would lose the generation-reuse semantics of one and the
owner-releases discipline of the other.

A whole-operator site is one raw metadata block (owned via `alloc_fn`), and
generated `ForwardPrepare` entry points prepare every site and then call
`BindContribOperatorWorkspace(runtime, 6000)` once. That generic infrastructure
computes the maximum per-worker external scratch demand across all contrib sites
(Attention, SwinAttention, RotaryEmbedding, and any future contrib operator) and
allocates at most one shared id-keyed block (`kContribOperatorWorkspace = 6000`)
through `alloc_with_id_fn`, binding every site to a uniform per-worker stride so
workers remain disjoint across groups while reusing one pool per context.
Serialized Prepare validates and configures a local candidate before publishing
the slot, reusing the existing metadata block when already large enough; failure
preserves the old slot and metadata. The plain ledger
removes successfully released blocks, so teardown releases only the final
published site block, while the managed ledger releases the shared workspace.
Forward never allocates or frees. Positive `num_threads` is prepared worker
capacity for Attention, Rotary, and other workspace-using contrib ops; zero
retains the legacy TCM/reference path without an owned external worker pool.

Teardown is reached even when construction fails part-way: the run context's
state is owned before the first allocation happens, so a failing
`ForwardPrepare` unwinds through the same destructor a successful context would
use.

## 3.3 What a consumer is given

Include `spacemit_epc.h` for the C or C++ SDK. Both interfaces use the same
`SpineTensorDesc` defined in `spacemit_ep_core.h`. The descriptor carries the
name, logical byte size, required alignment, and a `DLTensor`. The parsed
manifest holds these descriptors and owns the storage for names, shapes, and
strides. Metadata queries and `Run` use the same descriptors. Queries return
metadata with a null data pointer. Copy `mem` and bind the current data address
in that copy. The borrowed metadata is read-only for the lifetime of the
session or shared model state.

C++ clients use `spacemit::epc::SpineModel` and `SpineRunContext`. `Run`
accepts arrays of `const DLTensor *`. The caller provides sufficiently sized,
disjoint 64-byte-aligned buffers through completion of the synchronous call.
A null stride array denotes compact layout. An explicit array must match the
manifest element strides. The runtime validates device, offset, shape, dtype,
alignment, and address ranges before launching.

The SDK and compiler kit ship the pinned DLPack header and license under
`include/dlpack/` and `ccpkg/include/dlpack/`, respectively. The compiler CLI
is `epc_cli`. Its private compile driver is declared in
`tools/epc_cli/spine_epc_compile.h`.

## 4. Deploying a bundle

The DLPack C adapter reports ABI **2** and retains the earlier C function names.
Check the adapter ABI before using the DLPack call signatures. C++ model and
run-context symbols live in `spacemit::epc`.
The generated region ABI is **1**, and the whole-operator registry ABI is **4**.
Regenerate bundles and JIT units and rebuild native SDK consumers for the
matching release.

CMake derives the shared-library version and SONAME from `VERSION_NUMBER`.
The same release supplies `libspacemit_epc_runtime`, `libspacemit_core`, and
the EP. Schema, generated code, registry, and SDK use independent version
numbers.

`libspacemit_epc_runtime.so` depends on `libspacemit_core.so` by SONAME (and on
libc/libstdc++/libdl). The deployment machine must be able to resolve that
SONAME. A bundle does not carry a copy of the core library.

The runtime does **not** check the core library's version. `ep_version` and
`kernel_caps` are recorded in the manifest for a human to compare; nothing acts
on them. A deployment whose core library differs from the one the bundle was
built against can therefore change numerics silently. This is a known and
accepted limitation, not an oversight.

An x86 compiler can export a K3 bundle: Init runs on the x86 host to pack the
weights while Forward is cross-compiled for riscv64 and never loaded on x86.
Native riscv64 compilation still initializes and warms up the generated model
on the target. Export success on x86 is a compilation result; execution must
be validated separately on K3.

## 5. Producing a bundle

`tools/epc_cli/` is the compile side, in two pieces:

* `spine_epc_export` -- the internal process-global export sink, linked into
  the EP even when CLI tools are disabled. It has no ORT/CINN/JSON dependency.
* `epc_cli` -- the executable containing the private compile driver and bundle
  writer: session assembly, model admission, native warm-up and publication.
  It registers the EP library and appends its device through the public ORT
  plugin API, and uses the EP-owned sink. `SPACEMIT_EP_LIB` can select the plugin
  library; otherwise the loader resolves `libonnxruntime_ep_spacemit.so`.

Shared format, JSON and safetensors helpers live in `src/epc_runtime/`; the
runtime never depends on compiler/tool headers. The main project always builds
CINN, the `onnxruntime_ep_spacemit` shared target defined in `src/CMakeLists.txt`,
and the standalone EPC runtime. ORT adapter sources live in `src/frontend/onnxruntime/`.
The CLI additionally requires `SPACEMIT_EP_BUILD_TOOLS`; EP and EPC Python wheels
remain separately selectable. The internal `cmake/spine_ccpkg_runtime` project
builds the device core for the compiler kit without target ORT/ONNX/CINN.

The compilation session disables ORT's `WeightBiasQuantization` transformer.
TileCompiler already prepares real-domain FP32 bias for native INT8 Conv/Gemm;
rewriting it through `Round(bias / (input_scale * weight_scale))` and an INT32
cast can destroy valid floating bias when that code exceeds the INT32 range.
Preserving the original bias also avoids an unnecessary rounding step. All
other ORT optimizations remain enabled, and explicit bias DQ in the source model
retains its semantics. This policy is local to `CompileSpineModel`, not a change
to ordinary ORT sessions or a model-specific override.

Export happens at the point where the dispatch has already lowered, generated,
JIT-compiled and initialized a region, so there is no second compilation
pipeline. On x86 EPC, the plugin's Compile callback obtains real initializers
through `ValueInfo_GetInitializerValue` and the public tensor APIs. ORT resolves
raw data, typed fields, and external data; `src/frontend/onnxruntime/` imports
owned payloads directly into `SpineGraph`. Graph clones and extracted regions
share those immutable payloads. Each concrete TileCompiler executor retains
its graph for the lifetime of borrowed initializer bytes; frontend/init passes
own prepared derivatives. Compile-only uses the same graph-owned payloads and
requires no additional source-weight storage. Ordinary inputs carry static shape
and dtype only, without dummy input buffers. A per-executor `epc_compile_only`
option stops after lowering, code generation, host Init and export:
no device stream, ForwardPrepare, Forward, workspace, or execution plan is
created. Both the ORT compute callback and direct executor Predict reject
inference on such a session. Generated region symbols use a deterministic hash
of graph topology, attributes, tensor types and initializer contents, independent
of ORT's fused-node names. x86 JIT and native riscv64 JIT/EPC retain their
execution flow; backend streams are created only when dispatch needs one.

The constant arena is exported after a successful Init and read
only; the arena is zeroed *before* the pack runs, never after, because zeroing
afterwards would replace the packed weights with zeros and the bundle would be
self-consistently wrong.

The compile driver is also the only caller that builds the region's two
generated units into two DSOs rather than one (see
[bufferization.md](bufferization.md)). It has to: the Init DSO is what packs the
arena, and it must not be linked into the DSO the bundle ships.

The output is a transaction. Everything is written into a staging directory next
to the destination and swapped into place only after the whole model has been
admitted and exactly one region was exported. Cross EPC also requires successful
CreateSession completion; native riscv64 EPC additionally requires its existing
warm-up run to succeed. A failure leaves the previous bundle exactly as it was.

### 5.1 The two tools

`epc_cli` (`tools/epc_cli/spine_epc_cli.cc`, built when
`SPACEMIT_EP_BUILD_TOOLS` is on — which `scripts/build.sh` enables for both
developer and release builds) is a shell over `CompileSpineModel()`: every option is a field of
`SpineEpcCompileRequest` and every failure is the private driver's own message.

```
epc_cli --model model.onnx --output bundle-dir [--threads N] [--target NAME]
                     [--options 'KEY|VALUE ...' | --options FILE]
```

`--options` supplies session-local provider options using whitespace-separated
`KEY|VALUE` pairs or a text file with one pair per line. These values take
precedence over the corresponding CLI flags. The driver reserves
`SPACEMIT_EP_EPC_DIR` for the staging directory derived from `--output`.

Group dump and profiling hooks in the compiled bundle are enabled
independently through the provider options `SPACEMIT_EP_DUMP_TENSORS` and
`SPACEMIT_EP_DEBUG_PROFILE`, passed with `--options`. Either option, both, or
neither may be supplied; enabling one does not enable the other. The resulting
`model.json` records the effective settings in `instrumentation.dump` and
`instrumentation.profiling`.

The compile driver passes these settings through session-local provider options;
it does not change the process environment. An omitted option preserves the
corresponding existing environment setting. An explicit option overrides that
setting with its value as the diagnostic prefix (an absolute prefix such as
`<bundle>.dump` for tensor dumps and `<bundle>.profile` for profiles keeps the
diagnostics beside the bundle, outside its staged/published contents).
The EP writes profile JSON to `<prefix>_<timestamp>.json` when the
compilation session is destroyed. Native riscv64 compilation also executes its
warm-up and can write tensor dumps under `<prefix>`; x86 cross EPC does not
execute the device Forward unit.

These switches enable compilation instrumentation, not deployment recording.
For standalone runtime dumps, also set `SpineRunOptions::dump_dir`. For runtime
profiling, set a non-empty `SpineRunOptions::profile_prefix`; this requires a
bundle compiled with profiling instrumentation. Dump and profile remain independent.
The runtime uses `spacemit::core::SpineProfile`, just like the ordinary EP:
`StartProfiling()` at context creation, `StartPoint()` / `EndPoint()` for each
logical tile's group, and `EndProfiling()` at context destruction. Output uses the
ordinary `<prefix>_<YYYYMMDD_HHMMSS>.json` naming and core event format, including
`Kernel` events named `tile_group_<id>`. All runs, including warmup, are recorded.
There is no separate EPC event store, JSON writer, or clear/export API. Callers
must provide distinct prefixes for contexts that could otherwise share a filename,
and ensure the prefix's parent directory exists, as for ordinary profiling.

The device Forward compiler and ISA flags travel as provider options
`SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX` /
`SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH`, passed with `--options` or set as
environment variables. The priority is an explicit provider option, then the
environment, then the backend default. An explicitly empty provider option
masks the environment and selects the default. Provider or environment names
ending in `_CXX` / `_MARCH` remain device aliases; different values for a
canonical option and its alias at the same priority are rejected, matching
values are accepted, and compiler paths or ISA flag strings retain embedded
spaces.

There are two compiler roles: host and device. On x86 the host compiler is
selected automatically from PATH (`g++`, then `clang++`), independently of device
overrides. On rv64 `host_cxx = device_cxx`, including an explicit device compiler
override, for both JIT and EPC. Host ISA flags still follow the host architecture;
device ISA flags default to `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`
on riscv64, or use the explicit override. The kit root with shared headers and
architecture-specific libraries is the provider/environment option
`SPACEMIT_EPC_DEVICE_CCPKG_DIR` (for example
`--options "SPACEMIT_EPC_DEVICE_CCPKG_DIR|$CCPKG"`). Each
architecture's `target.txt` contains only `machine` and `kernel_caps`; compiler
defaults are not kit metadata. `kernel_caps` always includes `scalar`, including
accelerated kits (K3: `scalar,rvv,ime1,ime2`).

Release packages carry the installed `ccpkg/` and relocatable
`cc_env.sh`. The x86_64 package includes both host and riscv64 target kits; the
riscv64 package includes its native kit. Source `cc_env.sh` or pass the extracted
kit with the `SPACEMIT_EPC_DEVICE_CCPKG_DIR` option. C++ toolchains
and the standalone spine-runtime remain
separate dependencies; packaging the kit does not install those components.
Both architectures also carry the precompiled
`tools/epc_aot/epc_cli`. It loads the EP and ORT from the package `lib/`
directory via `LD_LIBRARY_PATH` (or `$ORIGIN/../../lib`); consumers do not need to build a CLI wrapper.
Packaging an EPC/CINN install without its installed CLI fails rather than
silently omitting the compiler. Repository-only EPC validation tools remain
excluded.

The private compile request carries instrumentation and device toolchain
settings as provider options. These options do not change the generated
runtime ABI.
There is no public compile API; the standalone runtime client ABI is described
in Section 4.

`samples/epc_model_runner` is the other half, and the one that proves the
point: it links **no onnxruntime** and no EP. It loads a bundle, runs it
(optionally from several contexts in parallel with `-c` / `--concurrency N`),
and writes each output as a raw payload.

```
epc_model_runner --model bundle-dir [--input name=file.bin]
                          [--runs N] [--warmup N] [-c|--concurrency N]
                          [--output-dir DIR] [--no-verify-weights]
                          [--dump-dir DIR] [--profile-prefix PREFIX]
```

`--output-dir` is opt-in: without it the run writes no output payloads and prints
a checksum per output instead.

The runner's `--profile-prefix PREFIX` enables core profiling; no additional
switch is needed. It is independent of `--dump-dir DIR`.
When these options are omitted, the runner reads `SPACEMIT_EP_DEBUG_PROFILE` for
the profile prefix and `SPACEMIT_EP_DUMP_TENSORS` for the dump directory. Explicit
CLI values override the corresponding environment variable independently; an
explicit empty string disables that option. Unset or empty environment variables
leave it disabled. Environment-derived profile prefixes receive the same context
suffixes as CLI prefixes. This fallback is applied by the runner before passing
`SpineRunOptions` to the runtime; direct C++ callers supply those options themselves.
 With one context, the
output is `<PREFIX>_<YYYYMMDD_HHMMSS>.json`; with multiple contexts the runner
appends `_ctx_<index>` to each prefix to avoid overwriting another context's file.
Profiles are written when the contexts are destroyed. Warmup is included, matching
the ordinary profiling lifecycle; timing summaries still exclude warmup. Profiling
overhead is included in measured latency.

For example, compile with `epc_cli --model model.onnx --output bundle-dir --options "SPACEMIT_EP_DEBUG_PROFILE|$PWD/bundle-dir.profile"`,
then run `epc_model_runner --model bundle-dir --profile-prefix model_profile`.

Compiling a whole model is what this path is for. The `test/backend/tile_compiler` e2e
cases stop at an in-process session and so cannot show that a compiled model
survives leaving the process; a bundle can, and that is the question a
full-model compile test is asking.

Omitted inputs receive a deterministic ramp. The runner prints the target,
grid and I/O signature before the run.

It reports latency and working set too, because "it finished" is not something
that can be compared with anything:

* per-context `min / mean / median / p90 / max` over the timed runs, plus the
  same figures over every sample when several contexts were used -- with several
  contexts the aggregate is the one that says whether running them together cost
  anything;
* an untimed `--warmup` (default 1) ahead of them: the first run on a fresh
  context pays for faulting in its arena and pointer tables, and that cost is
  real but paid once, so it is measured separately instead of averaged in;
* peak and current working set from `/proc/self/status` (`VmHWM` / `VmRSS`).
  `VmHWM` is a high-water mark over the whole process, read once at the end; the
  gap to `VmRSS` is the part the run contexts cost, which is the number a
  capacity plan wants. It does track the model: on yolov8n.q one context peaks at
  46.7 MiB and four at 75.0 MiB.

Under qemu these figures describe the emulator, not the target. They are worth
comparing between two runs of the same setup and not much else.

The compile driver supports x86-to-RISC-V export as described above. The model
runner must execute on the bundle's target (hardware or a compatible emulator).

## 6. Fully supported graph partitioning

EPC compilation prefers one region for a graph whose nodes all pass EP
capability checks and whose aggregate admission score reaches the existing
threshold. This also combines disconnected supported components. Whole-graph
selection avoids runtime partitioning's fanout/depth heuristics for shared
caches such as RotaryEmbedding inputs. Nodes initially skipped as constant-only receive explicit
capability checks before this shortcut, but contribute no admission score.
Partial-support graphs retain the existing partitioner. Ordinary EP execution keeps its original policy.

Large generated regions can exceed the runtime's default 16 KiB coroutine
stack. Use `SPERT_STACK_BYTES=131072` for the LightGlue depth-9 bundle, matching
the existing TileCompiler E2E setting. Its generated worker frame alone is
approximately 27 KiB; the manifest scratch size describes kernel scratch and
does not reserve coroutine stack memory. For example:

```bash
SPERT_STACK_BYTES=131072 epc_model_runner --model bundle-dir \
  --input keypoints=keypoints.bin --input descriptors=descriptors.bin \
  --output-dir outputs --warmup 0 --runs 1
```


<a id="python-inference"></a>
## Python inference: spacemit_epc

`spacemit_epc` loads an existing EPC bundle and runs it in the current process.
It is a separate `spacemit-epc` distribution from the ORT integration package
`onnxruntime-ep-spacemit`. It requires Python >= 3.9 and NumPy >= 1.21, and ships matching
`libspacemit_epc_runtime.so.<ep-major>` and `libspacemit_core.so.<ep-major>`
beside its Python modules. Packaging derives this suffix from the EP version;
the adapter loads the single runtime shipped in the wheel.
No Python ORT import, EP DSO, compiler, or ccpkg is needed for inference. The
platform wheel requires a compatible Linux architecture and system C/C++ runtime;
it is not a manylinux portability claim. The bundle must target the current
backend. Existing native SONAME resolution rules still apply in mixed processes.

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle") as session:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    image = np.load("input_0.npy")
    result = session.run(None, {inputs[0].name: image})
    selected = session.run([outputs[0].name], {inputs[0].name: image})
    print(session.grid_size)  # Read-only compiled worker count.
```

`get_inputs()`/`get_outputs()` return lists of immutable `NodeArg` descriptors:
`name`, `shape` (tuple), and `dtype` (`numpy.dtype`). `run(output_names, input_feed)`
requires exactly the input names from the manifest. Values must be NumPy arrays
with the exact shape and native-endian dtype; there is no implicit dtype cast or
preprocessing. Non-contiguous and unaligned arrays are supported by copying into
aligned native IO storage. Keep input values unchanged until the synchronous run
returns. `None` selects every output in manifest order; a sequence selects/reorders
the returned outputs, while the native runtime still computes the whole graph.
Returned arrays own their memory and remain valid after later runs or `close()`.

Each session loads once, owns one model and one context, and reuses aligned native
input/output buffers. The Python guard covers input preparation, Run, output
copy-out and close. Concurrent run/close on one session raises `RuntimeError`.
Each process creates its own session. The ctypes native call releases the GIL.
Explicit `close()` is idempotent. The context manager closes deterministically,
and an abandoned session has a finalizer. Inference on a closed session raises
an error. Copied metadata remains available.

Optional `dump_dir` and `profile_prefix` constructor keywords map directly to
`SpineRunOptions`. The bundle must have the corresponding compiled instrumentation;
the runtime validates profiling admission, and dumps require compiled dump hooks.
Profiling completes at close, so use a context manager. Python validation errors
are `TypeError`/`ValueError`; native load/run failures become `RuntimeError` with
the runtime diagnostic. Missing/incompatible shared libraries raise `OSError`.

### Building the independent wheel

On an already configured host or cross-build tree:

```sh
cmake -S . -B "$BUILD_DIR" -DSPACEMIT_EP_BUILD_EPC_PYTHON=ON
cmake --build "$BUILD_DIR" --target spacemit_epc_python_wheel -j
python3 -m pip install "$BUILD_DIR"/epc_python/dist/spacemit_epc-*.whl
```

`SPACEMIT_EP_BUILD_EPC_PYTHON` initially defaults to the value of
`SPACEMIT_EP_BUILD_PYTHON`. It can be enabled
independently of the ORT Python wheel. The build host needs setuptools and wheel;
the interpreter used for packaging needs no target Python development headers.
The `py3-none-linux_<arch>` wheel contains ctypes code rather than a CPython
extension. Install a cross-built wheel on the target. CMake install and the release
packager include the generated wheel in `python/`.

### C adapter boundary

C clients compare `SpacemitEpcAbiVersion()` with `SPACEMIT_EPC_ABI_VERSION`
before using the SDK. `SpacemitEpcCreate` owns a model and run context.
`SpacemitEpcGetTensorInfo` writes a `SpineTensorDesc` whose arrays and name
remain valid until `SpacemitEpcDestroy`.

`SpacemitEpcRun` accepts `const DLTensor *` for both arrays in manifest order.
It shares the C++ runtime's direct binding and storage requirements. Python
and the model checking tools prepare aligned buffers before calling Run.
C callers synchronize Destroy with every handle access. The status APIs
contain C++ exceptions and report errors in the caller's error buffer.
