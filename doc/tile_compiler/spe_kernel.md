# SPE Kernel ABI 与 CodeGen 发射契约（逐 kernel 说明）

## INT8 MatMul with real output

`pd_op.matmul` may carry `precision=int8` with `out_dtype=FLOAT16/FLOAT32` and
null output encoding slots. Its constant-weight algorithm emits the existing
15-argument `spe_mmt4d_quantize<int8_t,int8_t,out_type,m16n32k16,false,
EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>` ABI. `spe.out_dtype` selects the
actual template and artifact independently of `spe.dtype` (INT8).

Scale and bias payloads remain FP32: scale is `F_scale*W_scale`, bias is in
real units. The INT32 column-sum correction remains attached. No output zero
point is loaded, and MinMaxClip uses floating fields. Input pack/RHS strides
remain INT8 bytes; output strides are multiplied by the FP16/FP32 output width.
Bias DQ/Concat/optional Add belongs to `module_init`, with no pass-local payload
concatenation. This direct epilogue removes private intermediate INT8 rounding
and saturation under the frontend's explicit approximation policy.

## LayerNorm workspace and live normalization rows

`spekernel_ext::spe_layernorm_nc<T>` appends a nullable, currently unused
`void *workspace` to its original byte-strided NC ABI (16 read arguments).
`spe_layernorm_quantize_nc<int8_t>` uses the same first 15 arguments with FP32
gamma/beta, then input scale, input int32 zero point, output scale, output int32
zero point and workspace (20 arguments). Registered scalar/RVV implementations
reuse one FP16 row for DQ, normalization and Q. Scalar invokes FP16 LayerNorm
in place; RVV fuses DQ/statistics and affine/Q into two passes, retaining
ordered reduction and both FP16 rounding boundaries. External FP32 affine is
converted once per call into two further C-element FP16 segments. Statistics
and affine arithmetic remain FP32 (variance/sqrt use double for C > 1). Workspace is half-aligned and disjoint
from operands. The checked public `LayernormQuantizeWorkspaceElements(C)`
returns 3*C FP16 elements, shared by F16 lowering allocation and per-worker
6*C-byte temp budgeting; floating LayerNorm retains a zero scratch budget.

Per-tensor INT8 `dequantize_linear` with FP16 result emits the existing ten-argument
2D ABI as `spe_dequantize_2d<int8_t,_spe_fp16_>`. Scale remains FP32; the kernel
narrows in registers directly into FP16 output, with no intermediate Cast or
FP32 tensor. Other half-output DQ forms retain their existing legalization.

LayerNorm uses `C=product(shape[axis:])`; every normalized suffix dimension must
collapse to one positive physical channel step. Input/output steps and prefix
pitches are independent; affine remains dense. The unchanged kernel ABI receives
this checked geometry.

LayerNorm, Softmax and LogSoftmax derive live independent rows from
`IntersectRegions(iteration_region, defined_region)`. Their separate proof
rectangle expands LayerNorm's entire suffix (one reduction axis for Softmax)
to the full logical intervals while
preserving whole-region emptiness. Existing access/ownership proofs remain
mandatory; active reduction-axis slices are rejected. Kernel counts, offsets,
loop bounds and the nonempty guard use live rows, not padded capacity.


分段 view 重定向只改变边界 tensor 的 physical offset/stride，不改变任何 kernel
ABI 或 `ir::Call` 参数次序。`AcceptsSectionStorage` 默认允许，仅要求 Softmax/log_softmax
输入 slot 0 从 axis 开始的后缀连续，以及 YoloDecode raw 输入 slot 0 从 axis 1 起
后缀连续——该条件是布局无关的「除 batch 外全密」，NCW 与 NWC 两种布局都满足。
辅助输入和输出不受这两个输入策略限制；singleton 轴忽略无位移的 stride。
LayerNorm additionally validates input and output suffix collapse and unit-step
affine before aliases or redirects; incompatible suffixes use existing dense
materialization. This does not change any emitted argument count or order.
Softmax and LogSoftmax share CN row batching with independent physical row
pitches. Other independent axes remain explicit loops, so outer gaps do not
become a logical reduction extent. Both use the same workspace contract below.
各 lowering 仍须遵守实际存储契约。例如 pointwise 必须按
所有输入/输出的共同连续后缀决定 vector count，pixel gap 留在外层循环；DirectConv
feature pack 使用逻辑 input_channels 限制读取。逻辑 tail 不能按目标 pitch 扩大。
完整规划条件与事务回退见 [bufferization](bufferization.md#split--slice-分段存储族重定向)。

## 统一显式调用契约

Softmax and LogSoftmax use the same two-dimensional byte-strided memrefs as
extension reductions. Their nine ordered arguments are
`input, input_offset_bytes, input_strides_bytes, output, output_offset_bytes,
output_strides_bytes, c, n, workspace`. Each stride array is a separate
`MakeSpeArray({row_pitch_bytes, sizeof(T)})`. Both views retain their shape.
Each call normalizes `c` independent distributions of `n` elements.

| Normalized axis | Extension layout | Row pitch | FP32 workspace capacity |
| --- | --- | --- | --- |
| Non-final | NC `[n,c]` | Physical stride of the reduction axis | `c_capacity * (n+1)` |
| Final | CN `[c,n]` | Physical stride of the preceding axis, or `n*sizeof(T)` for rank one | `n+8` including the RVV FP16 batch-max slots |

The lowering proves that the worker owns the complete reduction axis and
computes offsets from the two bound storage maps. NC clips each column block
to the live width while keeping the original row pitches. Other axes remain
explicit loops across physical gaps. Empty workers guard calls.
`SoftmaxWorkspaceElements(nc,c_capacity,n)` sizes the reusable scratch.
LogSoftmax uses it to retain centered FP32 logits and stable logsumexp.

The registry selects scalar or RVV for FP32/FP16 storage. EmitC resolves
declarations by scope as well as name. The public `spekernel` Softmax
entries keep their original scalar pitch arguments. Regenerate JIT code and
re-export EPC bundles containing the previous `spekernel_ext` Softmax or
LogSoftmax calls before deploying the updated core.

SPE lowering 通过 `MakeSpeCall(func_name, reads, writes, attrs)` 生成唯一的
`ir::Call` 表示：`reads` 是完整且按 ABI 排列的运行时参数，`writes` 是依赖、
分配和验证使用的副作用集合。lowering 同时写入 `spe.name_space` 与
`spe.func_name`；`arch_space` 则在 EmitC 根据目标架构和调用属性选择。EmitC
只查注册表、选择架构/模板并按 `reads` 顺序渲染，不从 tensor shape、buffer 或
kernel 名称重建偏移、stride、几何或 epilogue 参数。

`MakeSpeArray` 产生可嵌套、可复制和可遍历的 IR 值，渲染为
`std::array<int64_t, N>{...}`，元素表达式保持 lowering 中的顺序。epilogue
使用不可变链：`MakeSpeEpilogue()` 初始化结构，连续的
`MakeSpeEpilogueUpdate(previous, field_path, value)` 代表单个字段赋值；driver
依据链中表达式的 loop 依赖放置声明和更新，EmitC 不推断不变性。

### Per-compilation artifact inventory

`SpeKernelTarget` pairs the logical architecture with the available RVV/IME1/IME2
artifacts. Native callers default to `NativeSpeKernelCapabilities()`. A cross
compiler supplies the selected device kit inventory explicitly through `Target`,
`TargetCapabilities`, loop-schedule analysis, and EmitC request. Permute block
selection and its ABI selector consume the same pair, including the vector-only
copy that clears IME without changing the inventory. No process-wide selector
state changes when native JIT and cross EPC are interleaved.

Forward selectors use the device pair; Init selectors use the current machine's
pair while preserving the already lowered device packing geometry. Link-time
retention remains guarded by the artifacts actually built into the native core.

### `spine_init` ordered preparation binding

`spine_init` accepts SPE-call Evaluate statements, nested host serial For
statements, and explicit top-level untiled Schedule preparation groups. Loop
bounds are static integers with a positive trip count; the
existing CodeGenC convention is `for (int32_t i = min; i < extent; ++i)`.
Parallel loops, unknown scalar variables, nested effectful calls, and other
statement kinds fail explicitly. Request construction and EmitC share the same
ordered structural validator. Rendering expands validated preparation groups
while preserving the scope of their serial loops.

Each syntactic producer has one or more tensor-valued writes, each with its own
session-lifetime allocation outside all loops. Its sources may be external initializers or
outputs of earlier **completed top-level statements**. A loop-produced tensor
becomes available after the whole outer loop completes; a different producer
inside that same loop cannot consume it as a completed tensor. This excludes
partially initialized and loop-carried dependencies. Both request construction
and rendering revalidate completion from the current tree, including when call
order has remained unchanged after a structural mutation.

A multi-section preparation such as constant Concat uses one explicit Schedule
group with full-buffer read/write declarations and no iteration bindings. Calls
may write the same tensor only inside that one group and completion epoch;
ordinary loops and separate groups still reject duplicate producers. The entire
group must finish before its output can be consumed. Undeclared accesses,
unwritten declared outputs, nested groups and premature reads are rejected.
See [bufferization.md](bufferization.md#constant-concat-preparation).

Discovery includes dependencies inside scalar loads and pointer-offset
expressions. A source records its read-argument index, canonical tensor token,
and exactly one initializer index or prepared-constant index. Binding checks
are per-output binding, ordered first by lexical call and then by tensor-valued
`write_args`. Each binding records the complete source list. All destinations
are bound before reads are validated; bare destination addresses are not sources,
while loads from any output of the same call remain invalid. The original IR
renders each call once, regardless of its output count. A complete consistent
substitution map renders all calls and
induction variables in their original scope. Init keeps host-safe kernel
dispatch and the existing runtime ABI.

The destination is a `kInternal` value. A value exported by `module_init` binds
to its forward tensor slot; a private preparation intermediate has no forward
slot (`tensor_slot == -1`) and uses a separate constant-buffer entry. Both use
the executor's session-lifetime allocation arena. Only actual yield results
enter the forward slot map; statement order is never used as yield ordinal.

Tensor and buffer names use the same leading-underscore normalization. Their
value, role, and external index must agree. Missing sources, future internal
reads, input/output roles, duplicate writes, unknown tensor tokens, conflicting
bindings, and invalid kernel argument counts fail during request construction.
EmitC checks the recorded output/source identities and ordering before rendering.

A `pd_op.assign_value` allocates a prepared buffer and its call reads name that
buffer as the destination. The source pointer comes from static literal storage
in the generated module. The same renderer handles fills, copies, packs,
arithmetic preparation, and ColSum.

### `spe_mv` (SE fully connected weights)

The explicit reads remain `(vec, weight, bias, out, k, m, epilogue)`.
Attributes `spe.dtype`, `spe.nb`, `spe.kb`, `spe.epilogue_type`, and
`spe.perm_inner` identify the kernel contract. Bias uses the compute dtype.
EmitC renders these attributes without reconstructing layout from tensor shapes.

`nb=kb=1` represents plain `[m,k,1,1]` SE weights. Packed FCs require group=1,
KB=8, NB=16 for FP32 or NB=32 for FP16, and validated logical block counts for each FC. `perm_inner=false`
uses FP16 `[1,ceil(m/32),ceil(k/8),32,8]`; `true` uses
`[1,ceil(m/nb),ceil(k/8),8,nb]`. Both FCs must share blocking and layout.

All layouts and architectures use `spe_mv<T,nb,kb,epilogue,perm_inner>`.
EmitC always emits the fifth argument, including `false` for row-major and
IME2 inner-K weights, and declares only this template. Four-argument symbols
are removed; clients and generated modules must rebuild. Inner-N selects the
RVV/scalar artifact with `perm_inner=true`. FP16 specialization chooses the false layout for an IME2/VLEN1024
target and the true layout otherwise, independently of compiled kernel inventory.
FP32 prepares the true layout with NB=16. Downstream kernel selection falls back
to scalar in the same prepared layout if the accelerated artifact is unavailable. No forward reordering or hidden target-based
interpretation of stored weights is allowed.

### `spe_fill_n`（init 常量填充）

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memory.cc
template <size_t element_bytes> void* spe_fill_n(void* dst, int64_t size, const void* val_ptr);
// size 是元素数；取 val_ptr[0] 的值 fill 整个 buffer（std::fill_n 语义）。
```

`pd_op.assign_value` 在 `module_init` 中写入已分配的输出 buffer。单值广播使用
`spe_fill_n<elem_bytes>`，`reads` 依次为 `dst`、`numel`、`val_ptr`。完整列表使用
`spe_memcpy`，`reads` 依次为 `dst`、源指针、总字节数。两种调用的 `writes` 都包含
输出张量。字面量转换为结果类型后，以同宽的无符号整数数组保存到生成模块的静态存储，
INT64 位模式直接保留。forward 的 pad 槽读取准备后的 buffer。`spe_fill_n` 的
1/2/4/8 字节实例在 `libspacemit_core.so` 导出并由 artifacts 保留。

> 本文档逐 kernel 描述其 **接口定义**（精确签名）、**ref**（参考实现，从源码提炼的核心语义）
> 与 **ir::Call**（lowering 侧 `MakeSpeCall` 装配的 read/write args + `spe.*` attr，及 codegen
> 最终发射的调用形态）。
>
> 权威依据（落代码前回读源码核对签名/stride 单位，禁止假想实现）：
> - codegen 发射：`src/paddle/cinn/backends/codegen_c_spine_ir.cc`（`PrintSpeKernelCall`）
> - lowering 装配：`src/paddle/cinn/hlir/spe/tile_op_strategy.cc`（`MakeSpeCall` 共享装配）与
>   `eltwise.cc` / `nn.cc` / `transform.cc`（各 op 类别的 lowering）
> - kernel-ext 声明见 `src/spine_kernel_ext/inc/spe_kernel_ext.h`，实现和模板实例见 `src/spine_kernel_ext/src/`。
> - scalar 实现：`thirdparty/spine-kernel/src/scalar/*.cc`（聚合进 `libspacemit_core.so`）

## Kernel 总表

The table lists retained public and extension ABI families. The current compiler pointwise route is the eight ext 2D families below; legacy 1D entries remain compatible. Architecture availability depends on the registered dtype/op instance, not the family name alone.

| Kernel | Scope | scalar | rvv | ime1 | ime2 | 详细说明 |
|---|---|:---:|:---:|:---:|:---:|---|
| `spe_unary_2d` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_clip_2d` | `spekernel_ext` | Yes | All 11 numeric types | No | No | [2D contract](#pointwise-2d) |
| `spe_binary_2d` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_cast_2d` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_unary_2d_quantize` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_binary_2d_quantize` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_quantize_2d` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_dequantize_2d` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_requantize_2d` | `spekernel_ext` | Yes | Registered instances | No | No | [2D contract](#pointwise-2d) |
| `spe_memcpy` | `spekernel` | 是 | 是 | 否 | 否 | [spe_memcpy](#spe_memcpy) |
| `spe_memcpy2d` | `spekernel` | 是 | 是 | 否 | 否 | [spe_memcpy2d](#spe_memcpy2d) |
| `spe_memcpy2d_quantize` | `spekernel` | 是 | 是 | 否 | 否 | [spe_memcpy2d_quantize](#spe_memcpy2d_quantize) |
| `spe_permute` | `spekernel` | 是 | 是 | 否 | 是 | [spe_permute](#spe_permute) |
| `spe_pack` | `spekernel` | 是 | 是 | 否 | 是 | [spe_pack](#spe_pack) |
| `spe_im2col_pack_2d` | `spekernel` | 是 | 是 | 否 | 是 | [融合 im2col pack](#spe_im2col_pack_2d-融合-im2colpack-spekernel-ime2) |
| `spe_mmt4d` | `spekernel` | 是 | 否 | 量化 | 是 | [spe_mmt4d](#spe_mmt4d) |
| `spe_mmt4d_quantize` | `spekernel` | 是 | 否 | 是 | 是 | [量化 mmt4d dispatch](#spe_mmt4d) |
| `spe_mmt4d_transb` | `spekernel` | 是 | 是 | 否 | 否 | [spe_mmt4d_transb](#spe_mmt4d_transb) |
| `spe_col2im_2d_nc` | `spekernel_ext` | Yes | F16/F16, F16/F32, F32/F32, I32/I32 | No | No | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_col2im_2d_nc_common` | `spekernel_ext` | Yes | F16/F16, F16/F32, F32/F32, I32/I32 | No | No | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_conv2d_transpose_mmt4d_pack_weight` | `spekernel_ext` | Yes | FP16/FP32 | No | No | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_conv2d_transpose_finalize` | `spekernel_ext` | Yes | FP16/FP32 | No | No | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_direct_conv2d` | `spekernel` | 是 | 否 | 否 | 是 | [spe_direct_conv2d](#spe_direct_conv2d) |
| `spe_unary` | `spekernel` | 是 | 是 | 否 | 否 | [spe_unary](#spe_unary) |
| `spe_unary`（Sigmoid/Swish 精确族） | `spekernel_ext` | 是 | 是 | 否 | 否 | [spe_unary 精确族](#spe_unary-精确族-sigmoidswish-spekernel_ext) |
| `spe_binary` | `spekernel` | 是 | 是 | 否 | 否 | [spe_binary](#spe_binary) |
| `spe_cast` | `spekernel` | 是 | 是 | 否 | 否 | [spe_cast](#spe_cast) |
| `spe_reduce_max_cn` | `spekernel` | 是 | 是 | 否 | 否 | [spe_reduce_max_cn](#spe_reduce_max_cn) |
| `spe_reduce_{nc,cn}` / `spe_reduce_quantize_{nc,cn}` (`spe_reduce_op`) | `spekernel_ext` | 是 | 是 | 否 | 否 | [扩展归约](#spe_reduce_avg_nc-kernel-ext) |
| `spe_resize2d_linear_nc` | `spekernel_ext` | 是 | 部分 | 否 | 否 | [spe_resize2d](#spe_resize2d_linear_nc--spe_resize2d_nearest_nc-kernel-ext) |
| `spe_resize2d_nearest_nc` | `spekernel_ext` | 是 | 是 | 否 | 否 | [spe_resize2d](#spe_resize2d_linear_nc--spe_resize2d_nearest_nc-kernel-ext) |
| kernel-ext convolution/pooling (v2 row-table) | `spekernel_ext` | 是 | 是 | 否 | 否 | [v2 row-table](#v2-行表窗口内核spe_conv2d_dw_nc-spe_pool2d_avgmax_nckernel-ext) |
| `spe_fill_n` | `spekernel` | 是 | 是 | 否 | 否 | 见下（init 常量填充） |
| kernel-ext convolution/pooling (v1，legacy) | `spekernel_ext` | 是 | 否 | 否 | 否 | [kernel-ext](#spe_conv2d_mmt4d_pack_weight) |

<a id="pointwise-2d"></a>
## Pointwise 2D ABI (current compiler route)

TileCompiler unary, binary, Cast, fused quantized unary/binary, per-tensor Q/DQ
and requantize select `spekernel_ext` 2D instances. Legacy public signatures
below remain compatibility references for other callers and per-axis Q/DQ;
they do not describe current pointwise call assembly. The historical ext
precise unary instances remain independent and are not selected by this route.

| Function | Template arguments | Reads |
| --- | --- | --- |
| `spe_cast_2d` | `I,O` | 8 |
| `spe_clip_2d` | `T` | 10 |
| `spe_unary_2d` | `I,O,op` | 9 |
| `spe_binary_2d` | `L,R,O,op` | 13 |
| `spe_unary_2d_quantize` | `I,O,op` | 13 |
| `spe_binary_2d_quantize` | `L,R,O,op` | 19 |
| `spe_quantize_2d` | `I,O` | 10 |
| `spe_quantize_2d` (Default explicit division only) | `I,O,Division` | 10 |
| `spe_dequantize_2d` | `I,O` | 10 |
| `spe_requantize_2d` | `I,O` | 12 |

Unary/Cast/Q/DQ/requantize begin with
`in, in_byte_offset, in_byte_pitch, out, out_byte_offset, out_byte_pitch, rows, cols`.
Unary appends `config`; fused unary appends `config, in_scale, in_zp,
out_scale, out_zp`. Q appends only `out_scale, out_zp`; DQ only `in_scale, in_zp`;
requantize appends `in_scale, in_zp, out_scale, out_zp`. Scales are f32 values
(including f16 Q); zero points are i32 values loaded from the integer parameter
storage. There is no Q/DQ config or unused encoding for the real-valued side.
The explicit-division overload is a separate symbol: `Division=float` or
`_spe_fp16_`, `I=float` or `_spe_fp16_`, and `O=int8_t` or `uint8_t`.
It casts operands and rounds the quotient in Division before integer RNE/add-zp/
saturation. Existing two-type symbols retain reciprocal-FP32 arithmetic.
Default consumes `quantize_dtype`; TileCompiler's ABI registry/prologue continue
to expose only the existing two-type declaration and reject the new metadata.

Binary begins with lhs/rhs/out pointer, byte offset and byte row pitch triples,
then `lhs_rows, lhs_cols, rhs_rows, rhs_cols`. Fused binary appends
`lhs_scale, lhs_zp, rhs_scale, rhs_zp, out_scale, out_zp`.
Each dimension must match or broadcast from one, preserving operand order.
The `pd_op.prelu` semantic selects `spe_binary_op::PReLU`: lhs is data and rhs
is slope. FP32/FP16 use the existing scalar/RVV 13-read binary ABI. The library
also registers signed int8 PReLU with the 19-read quantized ABI; TileCompiler
currently keeps PRelu Q/DQ explicit rather than binding those encodings.
Pointwise IR schema and backend QDQ capabilities are separate. TileCompiler's
fusion allowlist is Clip/Swish/HardSwish/Gelu (none/tanh) for unary and Add/Mul
for binary, with the native encoding checks. Default independently accepts all
of its registered unary/binary operators and may compose a bounded worker-local
DQ/F32/Q bridge when a native quantized kernel is unavailable or encoding-unsafe.
That Default bridge does not add a TileCompiler lowering or change this kernel
ABI. Only explicit `precision=int8` normalizes pointwise encoding slots; float
forms retain actual operands and any existing null tail. Pow's canonical RHS is
a Tensor; its legacy float rewrite must preserve an existing RHS and reject
encoded forms. Concat producer retargeting keeps its own consumer capability.

No `vector_scalar` attribute/template remains. Input/output types are separate
selector attributes (`spe.dtype`, `spe.lhs_dtype`, `spe.rhs_dtype`,
`spe.out_dtype`); codegen renders explicit reads without rebuilding geometry.

Columns are contiguous. Each nonempty row pitch is at least that operand's
column count times its element bytes, including single-row broadcasts.
Offset/pitch are bytes; they are not the old 1D element stride. Empty shapes
perform no accesses. Input/output rectangles require complete availability,
storage and defined-region proofs; partial overlap is unsupported. Exact
in-place pointwise operation follows the kernel's alias contract.

`hlir/spe/pointwise_call.h` owns the typed `Binary2DCall` runtime ABI mapping
for ordinary and quantized binary 2D families. Lowering encodes named addresses,
rectangles and unchanged parameter expressions; execution refinement decodes
and re-encodes the same contract. All offsets and pitches are bytes. The
`KernelAbi` registry remains metadata-only and is the common implementation
selector for refinement and codegen; EmitC does not reconstruct geometry.

`MakePointwise2DLoopNest` chooses a common contiguous suffix, then folds only
rows affine or wholly broadcast for every operand. Singleton tails do not
change logical broadcast identity. Mixed mapping/broadcast or unproved stride
equalities keep outer loops. A genuinely strided last axis becomes `[C,1]`.
`column_begin`, remaining loop boundary, first-row anchor and `covered_block`
are distinct; `PointwiseRectangleGuard` verifies every folded row. Copy and
requantize retain their previous row partition and now verify the complete
`PointwiseCoveredBlock` as well.

Requantize retains the old n/c partition, four-row RVV body and tail arithmetic.
It must not flatten a rectangle or use single-row calls as its compatibility
oracle. Its new 12-argument signature has geometry BEFORE the encodings;
the legacy 12-argument memcpy2d_quantize signature is incompatible. Scalar/RVV
pointwise and DQ arithmetic preserve their existing architecture paths.
Per-tensor extension Q rounds the f32 normalized value before adding zero point,
following ONNX even at odd-zero-point halfway values; its f32 reciprocal and
byte-pitch ABI remain unchanged. LUT/config preparation happens once per new call; LUT size decisions
use columns, preserving the former single-row numerical branch.

Only explicit per-tensor Q/DQ with count=1 uses this route. Per-axis Q/DQ keeps
its public segmented ABI, parameter axis and global parameter coordinates.
Floating SE uses two independently selected 2D ReLU/Swish/Sigmoid activations
(`activation0`/`activation1`, defaults Swish/Sigmoid). Each uses the existing
nine-argument unary ABI with byte offsets/pitches; Swish requests alpha=1 and
precision mode 0, while ReLU/Sigmoid receive null config. The integer SE lower additionally
supports prepared f16-to-i8 Q and shared 2D gate geometry;
preparation and attention lifetimes are unchanged. No pack or tensor scratch
is added by pointwise 2D normalization.

## 结论先行

1. 生成代码用**直接模板调用**（`spe_mmt4d<...>(...)`），**不用 `get_spe_*_function` 查表**。
   codegen 在 `CompileSpine` 里先收集本 region 实际 dispatch 到的 kernel（遍历 init/forward
   里的 `spe.kernel` call，按 selector 解析出 scope+arch），再由
   `SpeKernelEmitCDecls`（`src/paddle/cinn/backends/spe_kernel_emitc_prologue.{h,cc}`）
   **按需**生成这些 kernel 的模板声明，放进各自 dispatch 到的 namespace。实例聚合在
   `libspacemit_core.so`，二者满足「独立 TU 直接可用」，无需模板体可见。生成源因此
   **include `spe_kernel_data_types.h`、`spe_kernel_op_types.h`、`spert.hpp`
   和 `spacemit_epc_core.h`**（后者包含 `spacemit_ep_core.h`），不再拉入
   `spe_kernel_cxx.h` / `spe_kernel_ext.h` / `spe_kernel_def.h` / `spe_kernel_func_types.h`。
2. kernel 分两类：
   - **scalar kernel**（`thirdparty/spine-kernel`）：`spe_pack` / `spe_mmt4d` / `spe_unary` /
     `spe_binary` / reduce 家族 / `spe_memcpy`。普通浮点 unary（含 Sigmoid/Swish）
     remain public compatibility APIs; current pointwise lowering uses the ext 2D family above.
   - **kernel-ext**（`src/spine_kernel_ext/inc`，模板定义由共享库聚合）：`spe_im2col_2d` /
     `spe_conv2d_dw_nc` / `spe_conv2d_mmt4d_pack_weight` / `spe_reduce_nc`。后者以
     `spe_reduce_op` 模板参数区分规约语义，独立于第三方 `spe_reduce_{sum,avg,max}_{nc,cn}`。
3. 两类 memref 宏，stride/offset **默认都是字节**——例外是 `spe_memcpy2d_quantize`，
   它的 offset/stride 是**元素**（见 [spe_memcpy2d_quantize](#spe_memcpy2d_quantize)）：
   - `MEMREF_ARGDEF_STRIDEN_CXX(type,name,N)` → `void* name, int64_t name_offset, const std::array<int64_t,N>& name_stride`
     （`spe_pack` / `spe_mmt4d` / reduce 家族用）。
   - `MEMREF_ARGDEF_STRIDEN(type,name,1)` → `void* name, int64_t name_offset, int64_t name_stride_0`
     （`spe_unary` / `spe_binary` 用）。
   Legacy 1D unary/binary strides are element bytes. Current ext 2D strides
   are byte row pitches; scalar broadcasts use singleton shapes and canonical
   nonzero row pitch. The integer SE preparation/gating capability follows the 2D ABI.
   Release kernel 可能忽略 stride 或关闭断言，不能据此把浮点 stride 写成 1。
4. codegen 只读 `tensor->name`，**绝不碰 `tensor->shape`**——PIR shape context
   到 codegen 阶段已 dangling，解引用即 SIGSEGV。runtime 参数（shape/stride/几何/偏移）
   全部由 lowering 以显式表达式装配进 `reads`（`MakeSpeArray` 表达 `std::array`）；
   `spe.*` attr 只保留 selector/template 所需的元数据（dtype、block、kernel_shape、
   epilogue_type 等），codegen 不再从 attr 或 tensor shape 重建任何运行时参数。

## Forward argument address lifetime

Forward resolves each argument's typed address at its use site from the
existing slot map. It does not preload a local pointer for every argument at
worker entry: those pointers can remain live across unrelated groups and
overflow the fiber stack after compiler spilling. Constant and intermediate
slots read the executor-owned tables on the shared runtime context, capturing
only their two addresses; external slots read the captured `inputs`/`outputs` arrays. Slot precedence and byte-offset boundary
aliases are unchanged, and Prepare must still complete before a launch that
uses its allocations.

Bare tensor references and indexed loads/stores share this address resolution.
The complete cast expression is parenthesized before indexing or arithmetic;
indices, values and vector load forms keep their existing rendering. Local
TCM pointers retain their scoped declarations, and scalar loop/epilogue
variables are not substituted by name. Init uses its separate binding map and
keeps its existing source-dependency validation. ABI 1 shares
`mlir::speir::SpineCompilerRuntimeContext` between the host and generated code, and adds
the whole-operator site-context table the operators fill from their Prepare entry point.
The address-resolution rule does not guarantee the active kernel call-chain stack size.

公共 runtime 头是 ABI 版本与结构布局的唯一来源；生成源以 `static_assert` 对照
生成时预期版本，导出的版本函数返回头中的常量，三个入口继续检查版本与结构大小。
Init 成功后才发布常量表与 whole-operator 槽位表，Prepare 成功后才发布 intermediate 表；
所有表和 arena 都通过 context 的宿主 allocation hook 分配。`free_with_id_fn` 暂不调用；
当前 ABI 1 的生成 Init 用裸 `free_fn` 释放上一代最终 whole-operator 上下文；串行 Prepare
可在 replacement 成功发布后用相同 plain hook 释放旧的不足容量单块，Forward 不分配或释放。
失败保留原 slot 和 metadata。具体所有权、
ID、失败恢复和 Future 生命周期见
[bufferization.md](bufferization.md#emitc-runtime-context-与内存所有权)。

## 生成源 include 前缀

```cpp
#include <array> <cmath> <cstddef> <cstdint> <type_traits> <limits>
#include "spe_kernel_data_types.h" "spe_kernel_op_types.h" "spert.hpp"
#include "spacemit_epc_core.h"
using namespace mlir::speir::spekernel;
// + SpeKernelEmitCDecls() 按需内联本 region 用到的 kernel 声明（见下）
```

- 上述头通过 `spacemit_ep_core.h` 引入 DLPack。`SpineTemp` 和
  `MakeSpineUnaryConfig` 由 `spacemit_epc_core.h` 提供。`spe_kernel_block_*`（`spe_kernel_def.h`）、
  `spe_resize2d_nearest_mode`（`spe_kernel_ext.h`）与**本 region 实际用到的** kernel
  模板声明由 `SpeKernelEmitCDecls()` 内联在生成源里，随 codegen 一起维护——改 kernel ABI
  （`spe_kernel_func_types.h` / `spe_kernel_ext.h` / kEntries registry）时必须同步
  `spe_kernel_emitc_prologue.cc` 里对应的声明，否则 JIT 链接步骤会失败。
- `spe_kernel_op_types.h` 自行引入标量类型，定义 `IsBitSet/AnyBitSet`。
  `spe_kernel_data_types.h` 从 `spine-tensor-types` 引入类型并提供
  `numeric_limits_min/max`。两种包含顺序均可使用。启用 Zfh 的 RISC-V 构建
  使用原生 `_Float16`，x86 使用上游的软件 FP16 类型。
- Kernel-ext pointer types follow each declared ABI: existing entries commonly
  use `void*`; the ConvTranspose extension entries below use typed pointers
  with independent col input and accumulator output types. Implementations live in
  `mlir::speir::spekernel_ext::{scalar,rvv}` and selection requires an exported
  instance for the target's capabilities.

---

<a id="convtranspose-packed-matrix"></a>
## ConvTranspose and public matrix ABI

Col2im, weight packing and finalization use **element
strides**: col pitches count `in_type` elements and accumulator pitches
count `out_type` elements. Public
`spe_pack` and public matrix calls instead use **byte** offsets and strides.
`reads` contains all runtime arguments in declaration order, including destination
pointers; `writes` identifies the modified backing for dependency and lifetime
analysis. Destination pointers are not appended a second time during emission.

| Entry | Runtime read count | Write backing |
|---|---:|---|
| `spe_col2im_2d_nc<in_type,out_type,kh,kw,sh,sw>` | 14 | `acc` (read-modify-write) |
| `spe_col2im_2d_nc_common<in_type,out_type>` | 20 | `acc` (read-modify-write) |
| `spe_conv2d_transpose_mmt4d_pack_weight<T,nb,kb,perm_inner>` | 7 | `packed_weight` |
| `spe_conv2d_transpose_finalize<T>` | 9 | `output` |
| `spe_conv2d_transpose_finalize_quantize` | 9 | `output` (i8) |
| public `spe_mmt4d_quantize<i8,i8,i32,block,false,NONE>` | 15 | `col` (i32) |
| `spe_pack<bytes,bytes,mb,kb,false,false>` (public) | 9 | `packed_lhs` |
| public `spe_mmt4d` / `spe_mmt4d_transb`, NONE | 15 | `col` |

Col2im selection validates exactly four `(in_type,out_type)` pairs: F16/F16,
F16/F32, F32/F32 and I32/I32. Lowering sets both `spe.dtype` and
`spe.out_dtype`; the ABI registry renders both template arguments. F16/F16
rounds after every contribution addition, F16/F32 widens before F32 addition,
and I32/I32 adds without float conversion or saturation (the caller proves
all partial sums fit). Existing floating ConvTranspose selects F16/F32 or
F32/F32; native INT8 selects I32/I32. Accumulator allocation and scheduling
are unchanged. There are no separate `_i32` entry points.

The dual-type templates change C++ symbols, including the previous floating
entries. Rebuild ConvTranspose EPC bundles together with the corresponding
core library; old bundles and the new core cannot be mixed.

The fixed col2im entries cover K2S2, K3S3, K4S4, K8S8, K1X4S1X1 and
K1X8S1X8 with unit dilation. Other admitted geometries use the common entry.
All six families have actual dynamic-VL RVV implementations; selection does
not assume a fixed hardware VLEN. Matrix selection freezes the pair and weight
layout by dtype: public FP16 uses 16x32x8 / `[nb,kb]`; public FP32 transb
uses 8x32x8 / `[kb,nb]`. Both have public scalar fallbacks. TCM feasibility
is checked by schedule and does not select another matrix layout.
Pack always uses the public nine-argument byte-memref ABI and `SelectSpePackNs`.
The public 8x8 false/false RVV instances for 2/4-byte elements accept dynamic VL
and strided K views; there is no extension pack registry entry. A public NONE
matrix call still receives a valid neutral float
epilogue. FP16 pack receives a full aligned Kp zero row on all targets, as
required by IME2, and FP32 pack uses a typed scalar zero.
The compound lower explicitly declares that epilogue inside the valid tap window;
an epilogue used only as a nested call argument renders a reference, not a
declaration. The FP32 static scalar zero is cast to the existing read-only
`void*` pad ABI. Each complete K reduction writes F16 to F16, F32 to F32, or I8 to I32.
The integer NONE epilogue supplies per-tap columns-sum correction, with no
scale, bias or requantization. Integer output byte strides use sizeof(i32),
independent of one-byte packed inputs. All matrix accumulation is internal to the public kernel.

Each worker owns complete output pixels and accumulates in local F32 storage
for floating inputs, or I32 storage for native INT8.
Lowering emits clear, ordered tap contributions and one finalization as a
compound scheduled call. Col2im neither clears nor applies bias. Floating finalization
adds optional FP32 bias, applies FP32 clipping with infinite absent bounds and
converts once to the output dtype, including pixels with no contributions.
No overlap is accumulated directly into shared output storage.

Weight packing runs in Init with host-target artifact selection: x86 EPC uses
the scalar weight pack and emits target-selected Forward calls; native RISC-V Init can select RVV.
The registry, emitted declarations and retained shared-library instances must
agree. Full signatures, pointer origins, pitch semantics and registered block
tuples are in [the extension API reference](../okf-helper/references/convtranspose.md).

<a id="spe_im2col_2d_nc"></a>
## spe_im2col_2d_nc / spe_im2col_2d_nc_common（kernel-ext）

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
// 特化形式：kh/kw/sh/sw 模板参，dilation 固定 1（常见 conv 场景，便于未来特化向量化）
template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_im2col_2d_nc(void* data_im,   // NHWC [N, ih, iw, input_channels]
                      void* data_col,  // 连续 [oh*ow, kh*kw*group_channels]（局部 tile buffer）
                      std::array<int64_t, 2> i_size,    // ih, iw
                      std::array<int64_t, 2> i_stride,  // ih_stride, iw_stride（元素）
                      std::array<int64_t, 2> o_start,   // ohi, owi（全局 output 平面坐标）
                      std::array<int64_t, 2> o_size,    // oh, ow（本次 tile）
                      int64_t pad_t,
                      int64_t pad_l,
                      int64_t group_channels,   // ic/group
                      int64_t input_channels);  // ic

// 通用形式：所有几何（含 dilation）为 runtime 参数
template <typename T>
void spe_im2col_2d_nc_common(void* data_im,
                             void* data_col,
                             std::array<int64_t, 2> i_size,
                             std::array<int64_t, 2> i_stride,
                             std::array<int64_t, 2> o_start,
                             std::array<int64_t, 2> o_size,
                             int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                             int64_t dh, int64_t dw,
                             int64_t pad_t, int64_t pad_l,
                             int64_t group_channels, int64_t input_channels);
```

### ref

```cpp
// 对 o_start..o_start+o_size 的每个输出像素，gather 一行 kh*kw*group_channels 元素
for lh in [0, oh):                      # oh = o_size[0], ow = o_size[1]
    oh_i = (ohi + lh) * sh
    for lw in [0, ow):
        ow_i = (owi + lw) * sw
        for khi in [0, kh):
            ih_i = oh_i + khi*dh - pad_t
            if 0 <= ih_i < ih:
                iw_base = ow_i - pad_l
                if dw == 1 && group_channels == input_channels:   # group==1 整行 C 走 memcpy 快路径
                    逐 kw 列 batch memcpy / 零填充
                else:
                    逐 kwi 列 gather group_channels / 零填充
            else:
                fill kw*group_channels zeros
```

- 特化形式 `dh==dw==1`（`spe_im2col_2d_nc`），通用形式带 `dh/dw`（`spe_im2col_2d_nc_common`）。
- 两者都按 dtype 有 scalar 与 rvv 实例，选择器按目标 arch 命中。通用形式的 rvv 主体按运行时
  几何内部分派：`K == S` 且无 dilation/padding 的单 group 走「源顺序」平铺主体（K3 实测比参考
  快 1.49~1.95x），其余几何逐 run 拷贝（慢约 10%）——见 `doc/benchmark.md` 的
  `spe_im2col_patch_*` / `spe_im2col_common_*`。
- 2D NHWC gather；每个输出像素一行 `kh*kw*group_channels`。batch 由外层 n-loop 拥有。
- `i_stride` 显式传入（caller 从 input 物理 shape 算），kernel 不分支 boundary/scratch。
- `group==1 && dw==1` 走整行 C 的 `memcpy` 快路径（rvv 为等价的向量整段拷贝）；
  否则逐窗口列 gather `group_channels`。

### ir::Call

- lowering（`Conv2dIm2colMmt4dOp`）按 **dilation 选 func_name**（`dh==1 && dw==1` 走特化
  `spe_im2col_2d_nc`，否则 `spe_im2col_2d_nc_common`），并显式装配全部 11/17 个 runtime 参数：
  `read = [data_im, data_col, {in_h, in_w}, {in_ih_stride, in_iw_stride},
  {ohi, owi}, {oh=1, ow=output_count}, pad_t, pad_l, group_channels, input_channels, pad]`
  （`_common` 再把 `kh, kw, sh, sw, dh, dw` 作为 runtime 参数插入 `o_size` 之后）、
  `write = [data_col]`，attr `{name_space=spekernel_ext, dtype, kh, kw, sh, sw}`。
- codegen 只查注册表选 `arch_space`/模板并按 `reads` 顺序渲染：
  ```cpp
  spe_im2col_2d_nc<T, kh, kw, sh, sw>(data_im, data_col,
                                      std::array<int64_t,2>{ih, iw},
                                      std::array<int64_t,2>{iw*ic, ic},
                                      std::array<int64_t,2>{ohi, owi},
                                      std::array<int64_t,2>{oh, ow},
                                      pad_t, pad_l, group_channels, input_channels, &kSpinePackPadZero)
  // 或
  spe_im2col_2d_nc_common<T>(data_im, data_col, i_size, i_stride, o_start, o_size,
                             kh, kw, sh, sw, dh, dw, pad_t, pad_l, group_channels, input_channels, &kSpinePackPadZero)
  ```

---

<a id="spe_permute"></a>
## spe_permute（scalar / rvv / ime2）

### 接口定义

```cpp
template <size_t bytes>
void spe_permute(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                 MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                 STATIC_RANGE_ARGS(in_size, 2), void *cache_buffer);
```

`spe_kernel_artifacts.cc` 按元素字节数 `1/2/4/8` 选择 `spekernel` 实现；`1/2/4` 字节的 IME2 对特定 tile 形状走专用路径，其余情况与 `8` 字节均走 RVV / scalar 实现。

Tile byte-transpose staging uses three independent 16,384-byte TCM buffers:
A (input), B (output), C (the existing cache pointer). Both `spe_memcpy2d` and
`spe_permute` retain eight ordered reads; strides/offsets are bytes:

```text
memcpy2d(src, src_offset, src_M_pitch, A, 0, cur_n, cur_m, cur_n)
permute(A, 0, [cur_n,1], B, 0, [cur_m,1], [cur_m,cur_n], C)
memcpy2d(B, 0, cur_m, dst, dst_offset, dst_N_pitch, cur_n, cur_m)
```

`cur_m/cur_n` clip fixed 128x128 blocks; no uninitialized padding is read.
Compact 128x128 byte transpose uses the existing IME2 specialization, while
short blocks may use its existing RVV fallback. `MakeSpeCall` records both B
and C as writes for the transpose. No allocator is hidden in the kernel;
all three buffers are priced and placed by the shared schedule/allocation plan.
Artifact eligibility comes from `SelectSpePermuteNs`, including compiled
availability, not just the target's architectural IME2 flag. Unstamped staging
also requires sufficient headroom and full-operator logical family admissibility;
this does not guarantee complete IME2 blocks in each worker's active tile.
P3 one-byte direct calls carry `spe.permute_vector_only = int{1}`: this is
an explicit RVV/scalar algorithm selection. The ABI selector clears only the
IME field in a copy of the target, then uses the existing compiled artifact
selector. The attribute accepts only integer 0/1; 1 requires one-byte elements.
Absent/zero keeps normal dispatch. Staged byte calls and ordinary 2/4-byte
calls remain unmarked. No runtime parameter, scratch or public ABI changes.
This protects P3 direct row pitches from legacy compact-only IME2 branches;
external calls to the public IME2 entry retain their existing restrictions.

See [loop_schedule.md](loop_schedule.md) for the shared geometry filter,
algorithm replay, exact workspace and nominal traffic accounting.


---

<a id="spe_pack"></a>
## spe_pack（scalar / rvv / ime2）

公共 RVV 的 `<2,2,8,8,false,false>` 和 `<4,4,8,8,false,false>` 支持动态 VL、
两个输入字节 stride 和完整物理 padding；其余 RVV/IME2 实例仍要求 K 连续。
ABI selector 检查 lowering 的 `reads[2]` 字节 stride，将第二项是否已证明等于
dtype 字节数传给 `SelectSpePackNs`。artifact selector 只允许上述两组实例在
非连续或未知 K stride 时使用 RVV，legacy 实例回到 scalar。此规则同时覆盖
runtime MatMul 两个操作数和 init weight pack，不从 shape/transpose 标志推导 stride。
直接调用 `SelectSpePackNs` 默认 `contiguous_inner=true`，延续已有调用者的连续性前提；
公共 runtime factory 无 stride 参数，legacy 实例仍由调用者保证连续。

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_pack.cc
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb,
          bool perm_inner, bool perm_outer>
void spe_pack(MEMREF_ARGDEF_STRIDEN_CXX(in_type,  in,  2),
              MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
              STATIC_RANGE_ARGS(in_size, 2),     // [M, K]
              STATIC_RANGE_ARGS(out_size, 4),    // [.., .., mb, nb]
              void* pad_raw);
```

### ref

```cpp
pad_val = reinterpret_cast<out_type*>(pad_raw)[0]    // 无条件读，见下方坑
src = in + in_offset; dst = out + out_offset
// 四种 perm 组合选择布局（以 !perm_inner && !perm_outer 为例）：
//   [m, n] -> [m//mb, n//nb, mb, nb]
for mc in [0, out_size[0]):                    // m block
  for nc in [0, out_size[1]):                  // n block
    for mi in [0, mb):
      for ni in [0, nb):
        m_idx = mc*mb + mi; n_idx = nc*nb + ni
        dst[mi*nb + ni] = (m_idx<M && n_idx<K) ? src[m_idx*in_stride[0] + n_idx*in_stride[1]]
                                               : pad_val
```

四种 `perm` 布局：

| perm_inner | perm_outer | 输出布局 |
|---|---|---|
| false | false | `[m//mb, n//nb, mb, nb]`（行主序 tile，A 矩阵用） |
| true | false | `[m//mb, n//nb, nb, mb]`（tile 内转置，B 矩阵 f32/f16 用） |
| false | true | `[n//nb, m//mb, mb, nb]` |
| true | true | `[n//nb, m//mb, nb, mb]` |

### ir::Call

- lowering（conv 的 A-pack）：显式装配全部 9 个 runtime 参数（offset/stride 全为字节单位）：
  `read = [temp_im2col, 0, {K*bytes, bytes}, temp_pack, 0, {kc*mb*kb*bytes, mb*kb*bytes},
  {m_tile, K}, {mc, kc, mb, kb}, pad]`、`write = [temp_pack]`，
  attr `{name_space=spekernel, dtype, mb, kb, perm_inner, perm_outer}`。
- codegen 只渲染 lowering 的 `reads` 顺序：
  ```cpp
  spe_pack<bytes, bytes, mb, kb, false, false>(
      in, 0, {in_cols*bytes, bytes},             // im2col [mb, K] 行主序
      out, 0, {kc*mb*kb*bytes, mb*kb*bytes},     // [nc,kc,mb,kb]
      {in_rows, in_cols}, {out_nc, out_kc, mb, kb}, &kSpinePackPadZero)
  ```
- **坑**：`pad_raw` 入口无条件 `reinterpret_cast<out_type*>(pad_raw)[0]` 读 pad 值，tile 整除时也
  **不能传 `nullptr`**。lowering 用 `MakeSpePadZero()` 表达该参数，渲染为文件级
  `&kSpinePackPadZero`（零 float，兼容 fp32/fp16）。

For `spe_pack`, the generated zero-pad row covers the second input extent.
A runtime KN pack can put an active column tail in that extent; codegen then
uses the static packed capacity `out_size[perm_outer ? 0 : 1] * spe.kb`
as its upper bound. It validates positive static geometry and checked capacity
arithmetic; an unprovable bound remains an error. This changes neither the
packed layout nor the nine-argument kernel ABI.

---

<a id="spe_mmt4d"></a>
## spe_mmt4d（scalar / ime2）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_mmt4d.cc
template <typename lhs_type, typename rhs_type, typename out_type,
          typename kernel_block, bool blockwise_output, size_t epilogue_type>
void spe_mmt4d(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
               MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
               MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
               int64_t m, int64_t n, int64_t k,
               int64_t m_start, int64_t n_start,
               void* epilogue);   // spe_epilogue_params_t<float>*，非裸 bias 指针
```

`kernel_block` 即 `spe_kernel_block_m{mb}n{nb}k{kb}`（`spe_kernel_def.h`），`mb/nb/kb` 由 block 类型定。

### ref

```cpp
kc = ceil(k/kb)
bias = epilogue->parameters.AddBias.bias + (n_start/nb) * bias_stride_0   // 可能 null
for mi, mc: mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]:
  valid_m = min(m-mi, mb)
  for ni, nc: ni += nb, rhs_ptr += rhs_stride[0]:
    valid_n = min(n-ni, nb)
    accumulator[mb*nb] = 0
    for ki in [0, kc):                          // K 规约
      // C[mc, nc] += A[mc, ki] @ B[ki, nc]，块内 [mb,kb]x[kb,nb]
      ...
    out_val = accumulator  // 再按 epilogue_type 走 bias / MinMaxClip / inplace_add / mul_scalar ...
```

- 字节 stride（`[nc,kc,mb,kb]` 布局）：lhs m-block = `kc*mb*kb`、行 = `mb*kb`；rhs n-block =
  `kc*nb*kb`、行 = `nb*kb`；out m-block = `mb*oc`、行 = `oc`（均乘 elem bytes）。
- **epilogue 末参是 `spe_epilogue_params_t<float>*`**，不是裸 bias 指针。scalar 会
  `reinterpret_cast` 后按结构体解引用 `AddBias.bias` / `bias_stride_0` / `MinMaxClip.f_*`。

### ir::Call

- lowering（`Conv2dIm2colMmt4dOp`）按 `op.perm_inner()` 选 kernel 名（`spe_mmt4d` /
  `spe_mmt4d_transb`），显式装配全部 15 个 runtime 参数（三个 memref 的
  ptr/offset/stride 都在 `reads` 中，字节单位）：
  `read = [temp_pack, 0, {kc*mb*kb*B, mb*kb*B}, rhs, rhs_off, {kc*nb*kb*B, nb*kb*B},
  out, out_off_phys, {mb*C_phys*B, C_phys*B}, m, n, K, m_start, n_start_global, epilogue]`、
  `write = [out]`，attr `{name_space=spekernel, dtype, lhs/rhs/out_dtype, mb, nb, kb, epilogue_type}`。
- `n_start` 的 ABI 含义是 **global logical output C**,即
  `MakeOutputAxisBlock(output.iteration_region.axes[C], ocb, n_tile).logical_begin`。
  它选择 packed rhs block 与 bias block，并参与
  `output_channels-n_start` 的逻辑尾块 clamp。`out_offset` 及 output strides 则完全属于
  **physical allocation**：逻辑点减 `output.storage.origin`，再使用 bound view 的
  实际元素 stride；默认 stride 只从静态 physical shape 推导。第二个逻辑 strip 因而可以 `n_start>0` 且
  `out_offset` 的 C 分量仍为 0。
- codegen 只查注册表选 `arch_space`/模板并渲染 `reads`；epilogue 是 lowering 预先调度的
  不可变链（`make_epilogue` + 逐字段 `epilogue_update`），kernel 调用引用其最终值：
  ```cpp
  spe_mmt4d[_transb]<T, T, T, spe_kernel_block_m{mb}n{nb}k{kb}, false, {epilogue}>(
      lhs, 0, {kc*mb*kb*bytes, mb*kb*bytes},
      rhs, 0, {kc*nb*kb*bytes, nb*kb*bytes},
      out, out_offset_phys, {mb*C_phys*bytes, C_phys*bytes},
      m, n, k, m_start, n_start_global, &mmt4d_epi_<id> /* 或 nullptr */)
  ```
  `_transb` 的 rhs stride 数值不变（`nb*kb == kb*nb`），仅 rhs 内层读法转置。
- Lowering assembles bias, clip bounds and quantization fields. Parameter
  byte strides follow the actual payload dtype: `nb*4` for ordinary F32,
  `nb*2` for HP F16. FP16 HP uses `spe_epilogue_params_t<_spe_fp16_>`;
  INT8 HP uses the float container with explicitly converted half bias/scale
  pointers. See [Dense HP epilogue contract](qdq_representation.md#dense-hp-epilogue-contract).
- **block 必须是 scalar 已实例化的组合**（否则 link `undefined symbol`）。fp32 RVV 场景
  `DecideInnerTileMMT4D` 产 `{8,32,8, perm_inner=true}` → `spe_mmt4d_transb<m8n32k8>`；fp16 IME
  产 `{16,32,8}` → `spe_mmt4d<m16n32k8>`。

---

<a id="spe_mmt4d_transb"></a>
## spe_mmt4d_transb（scalar / rvv）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_mmt4d_transb.cc
template <typename lhs_type, typename rhs_type, typename out_type,
          typename kernel_block, bool blockwise_output, size_t epilogue_type>
void spe_mmt4d_transb(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
                      MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
                      MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                      int64_t m, int64_t n, int64_t k,
                      int64_t m_start, int64_t n_start,
                      void* epilogue);
```

与 `spe_mmt4d` 完全同构（同一 ABI，同一 epilogue 结构体），唯一差异是 **rhs inner tile 读法**：

```cpp
// spe_mmt4d       : temp_rhs_data[ni_idx * kb + ki_idx]   // rhs [nb, kb]
// spe_mmt4d_transb: temp_rhs_data[ki_idx * nb + ni_idx]   // rhs [kb, nb]
```

lhs 读法（`[mb, kb]`）与输出写回（`blockwise_output`）不变。`perm_inner=true` 时 weight
pack 成 `[nc, kc, kb, nb]`，由本内核消费。epilogue 走 if-else 精确匹配（`ADD_BIAS_MINMAXCLIP` /
`ADD_BIAS_LEAKYRELU` / `LEAKYRELU` / `NONE` / `MULSCALAR`），非 bitmask。**纯 bias 不加
`ADD_BIAS` 实例**——Conv specialization 把裸 bias 归一化成 `ADD_BIAS_MINMAXCLIP`，
lowering 直接传递 attr（`spe.epilogue_type=136`）
+ 显式的类型边界 clip 值（等价于不裁剪）。

### ir::Call

- lowering 侧不单独装配——`LowerConv2dIm2colMmt4d` 按 `perm_inner` 直接把 func_name 设成
  `spe_mmt4d_transb`，reads/writes 与 `spe_mmt4d` 完全一致（15 个 runtime 参数）。
- 注册表中两者是独立条目（各自 selector/template），模板名由 func_name 决定；rhs 的字节
  stride 保持不变（`nb*kb == kb*nb`）。epilogue 归一化：有 bias 时 `spe.epilogue_type=136`
  （`ADD_BIAS_MINMAXCLIP`），`f_min_value` 按 clip 有无选常量边界（relu 0.0f）或类型边界
  （纯 bias，无界 clip）。
- scalar 已实例化 `m8n32k8` 的 `ADD_BIAS_MINMAXCLIP` / `NONE` / `MULSCALAR`（无裸 `ADD_BIAS`）。

---

<a id="spe_direct_conv2d"></a>
## spe_direct_conv2d（scalar / ime2）

The RHS pointer may address DDR, tile-local staged TCM, or whole prepared TCM;
this does not change the 17-argument kernel ABI. DDR lowering uses
`ParameterPointer` with the global grouped packed block offset in elements,
then passes zero `weight_offset` bytes. Local block staging passes a local
pointer and zero offset; whole staging/preparation uses the existing local
block byte offset. Thus the bound storage origin is applied once.

### channel 坐标契约

`LowerConv2dDirect` preserves the 17 runtime read arguments. `n_start` is
logical output C within the current convolution group; bias/quantization
pointers already select that group's slice. For an ungrouped convolution this
is the global logical C coordinate.

DDR RHS selects the global packed block through `ConvGroupWeightBlock` inside
`ParameterPointer` and passes zero `weight_offset`. A locally staged block also
passes zero offset because its copy already selected the block. Whole locally
staged or prepared RHS uses the group's local channel block as a byte offset
into its resident packed weights.

`out_offset` and output strides describe the physical allocation, including a
channel strip's storage origin. The effective N count clamps both the current
window and the logical tensor end; padded `nc*nb` never enlarges that tail.

---

<a id="spe_conv2d_mmt4d_pack_weight"></a>
## spe_conv2d_mmt4d_pack_weight（kernel-ext）

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T, size_t nb, size_t kb, bool perm_inner>
void spe_conv2d_mmt4d_pack_weight(void* weight,   // [oc, ic, kh, kw]
                                  void* packed,   // [g, nc, kc, nb, kb] 或 [g, nc, kc, kb, nb]
                                  int64_t ic,       // 每 group 输入通道（权重 dim1）
                                  int64_t kh, int64_t kw,
                                  int64_t oc,       // 全量输出通道（m 尾零填充守卫）
                                  int64_t group,    // group 数
                                  int64_t nc_start,  // group 内 N block 起始索引
                                  int64_t nc_count); // group 内本次 pack 的 N block 数
```

### ref

```cpp
k = kh*kw*ic; kc = ceil(k/kb); kspan = kh*kw
ocg = oc/group; nc = ceil(ocg/nb); group_numel = nc*kc*nb*kb
for g in [0, group):
    wg = weight + g*ocg*ic*kspan
    pg = packed + g*group_numel
    for nc_i in [nc_start, nc_start+nc_count):
        oc_base = nc_i*nb
        for kci in [0, kc):
            for ni in [0, nb):
                oc = oc_base + ni
                for ki in [0, kb):
                    k_idx = kci*kb + ki
                    val = (k_idx < k && oc < ocg) ? wg[((oc*ic) + k_idx/kspan)*kspan + k_idx%kspan] : 0
                    if perm_inner:
                        pg[(((nc_i*kc) + kci)*kb + ki)*nb + ni] = val   // [kb, nb]
                    else:
                        pg[(((nc_i*kc) + kci)*nb + ni)*kb + ki] = val   // [nb, kb]
```

- pack conv2d weight `[oc,ic,kh,kw]` → mmt4d rhs `[g,nc,kc,nb,kb]`（或 transb 的 `[g,nc,kc,kb,nb]`）。
  按 nb-block 循环，caller 循环 `nc in [nc_start, nc_start+nc_count)`。init 侧一次性
  `nc_start=0, nc_count=nc` pack 全部段。`perm_inner` 只翻转 inner 索引顺序，size 不变。
- `perm_inner=false` → `[g,nc,kc,nb,kb]`（`spe_mmt4d` 读）；`true` → `[g,nc,kc,kb,nb]`
  （`spe_mmt4d_transb` 读）。命名与 `spe_pack` 的 `perm_inner`（inner-tile 转置）一致。
- **group 语义**：grouped conv 是 `group` 个**互相独立**的卷积问题共享一个权重张量 ——
  group g 占输出通道 `[g*ocg, (g+1)*ocg)`、读输入通道 `[g*ic, (g+1)*ic)`（ONNX 权重
  `[oc, ic/group, kh, kw]` 与 `[group, oc/group, ic/group, kh, kw]` 同内存）。因此这里的
  `ic` 是**每 group** 输入通道、`oc` 是**全量**输出通道，`nc`/`kc` 都是**每 group** 分块数，
  packed 的 group 步长恰为一个 group 的体积；消费者按 `g*nc + (c % ocg)/nb` 选块，
  **不是** `c/nb`（`nb ∤ ocg` 时两者不等）。`group == 1` 时所有表达式退化回原式。

### ir::Call

- lowering（`LowerConv2dPackWeight`，init 路径）：显式装配全部 10 个 runtime 参数：
  `read = [weight, packed, ic, kh, kw, oc, group, 0, nc, pad]`、`write = [packed]`，
  attr `{name_space=spekernel_ext, dtype, nb, kb, perm_inner}`。
- codegen 的 `SpineTileCompilerInit` 段用同一结构化渲染器（HostArch 选 host 安全
  namespace），把 reads 里的 tensor 绑定到 `weights[]` / `constant_buffer[index]`。
  公共 Init prologue 按 [bufferization 规划](bufferization.md) 分配一次常量 arena，
  在首个调用前绑定全部视图，以下展示其中一个 Pack 的绑定：
  ```cpp
  // constant_buffer is an executor-owned pointer table allocated through the same hook.
  void* arena = runtime->alloc_with_id_fn(runtime->executor_handle, 2000, <planned_arena_bytes>, 0);
  constant_buffer[<index>] = static_cast<unsigned char*>(arena) + <planned_offset_bytes>;
  spe_conv2d_mmt4d_pack_weight<T, nb, kb, perm_inner>(
      const_cast<void*>(weights[<weight_idx>]),
      constant_buffer[<index>], ic, kh, kw, oc, group, 0, nc, &kSpinePackPadZero);
  ```
  packed 视图跨度为 `group * nc * kc * nb * kb * elem_bytes`（transb 不变）；arena 容量、对齐、
  偏移及 Init 临时量复用由 bufferization 决定，kernel 调用不再决定分配大小。

---

## spe_im2col_pack_2d（融合 im2col + pack，spekernel，ime2）

### 接口定义

```cpp
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb,
          size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w,
          size_t dilation_h, size_t dilation_w>
void spe_im2col_pack_2d(void* in, int64_t in_offset, const std::array<int64_t, 2>& in_stride,
                        void* out, int64_t out_offset, const std::array<int64_t, 2>& out_stride,
                        const int64_t* input_shape, const int64_t* output_shape,
                        int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom,
                        int64_t output_start, int64_t output_count, void* pad_raw);
```

把 im2col gather 与 A 矩阵 pack 合成一次调用：NHWC 输入直接写成
`[mc, kc, mb, kb]`，没有 `temp_im2col` 中转，也没有单独的 `spe_pack`。K 轴顺序与
`spe_im2col_2d_nc` + `spe_pack` 完全一致——**kh、窗口列、通道，通道在最内**（scalar
参考按 `input_w_data[wb_ic_i * kb + kbi]` 读取从 `iw` 开始的行，每步一个通道）。
权重侧必须用同一顺序打包，否则每个 tap 会配上错误的激活。

- `input_shape = [h, w]`、`output_shape = [OH, OW]` 是**本 tile** 的范围：kernel 用
  `mz / output_shape[1]` 解码行序号，`ih = oh * stride_h`，所以 `in` 已经指向窗口第一行的
  位置。空间 padding 由生产者（`pd_op.permute_expand_single_axis`）提前填充，lowering 将
  `pad_left`、`pad_right`、`pad_top`、`pad_bottom` 全部传 0。
- `in_stride[1]` 是**字节**通道步长，wrapper 由它反推 `ic` 并要求 `kernel_w * ic` 的
  K 分块数符合已注册的实例；因此输入的通道数必须等于 `channel_align`（4）。
- fused pack 会读取 `pad_raw` 的填充值，包括尾块的填充。lowering 因此传 `module_init`
  结果 buffer 的真实地址。
- K1 的 `mb=8, kb=8` INT8 组合支持 `3x4 / 6x6 / 7x8`。其中 `6x6` 的 RVV 路径
  处理已补边的 C4 同行完整块，并按字节使用 MC 和 KC pitch。显式补边、跨行和尾块走 scalar。
- K3 的 `mb=16/32, kb=16` 已注册 `3x4 / 6x8 / 7x8`（扩展后的 kernel 宽），
  `stride=2, dilation=1`，i8→i8。mb16 对应普通量化 MMT4D `m16n32k16`，
  mb32 对应 HP `m32n32k16`，两者的 kb 都等于本 kernel 的 kb。

### ir::Call

- lowering（`LowerConv2dExpandIm2colMmt4d`）：`spe_im2col_pack_2d` 之后接
  `spe_mmt4d_quantize`，循环嵌套只有 `[n, oh]`（见
  [op_strategy](op_strategy.md#pd_opconv2d_expand_im2col_mmt4d)）。
- `input_shape` / `output_shape` 是 `const int64_t*` 参数，lowering 用
  `MakeSpeArrayPointer` 生成 `std::array<int64_t,2>{...}.data()`：临时量活到包含该
  kernel 调用的完整表达式结束，指针恰好对这个调用有效。

---

## v2 行表窗口内核：`spe_conv2d_dw_nc` / `spe_pool2d_avg/max_nc`（kernel-ext）

Pool2D / DWConv2D 的统一 compute ABI（设计：`.agents/specs/2026-08-28-pool2d-dwconv-row-table-abi-design.md`）。
编译器路径**只发射 v2**；v1 dense-frame ABI 保留为兼容面（见下节）。

DW v2 registers NB16/32/64/128 for each supported geometry, including
7x7/s1/d1. FP32/FP16 use `ADD_BIAS_MINMAXCLIP`, and INT8 uses
`ADD_BIAS_MINMAXCLIP_REQUANT`. An RVV target rejects NB greater than
`min(128, 2 * VLEN_bits / element_bits)` at artifact selection. The RVV kernel
also checks the executing core's capacity. Strides are in elements, and each
packed weight block uses `[KH,KW,NB]`.

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h（mlir::speir::spekernel_ext::{scalar,rvv}）
template <typename T, size_t nb, size_t kh, size_t kw,
          size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T* const* input_rows,   // 行表：每逻辑窗行一个指针（null=图像 padding 行）
                         void* weight, void* out,
                         int64_t input_row_count,      // 行表运行时长度（>= 本调用几何触达的行数）
                         int64_t valid_w_begin, int64_t valid_w_end,  // 语义有效列范围 [begin, end)
                         int64_t iw_stride,            // 相邻逻辑 W 列的元素 stride
                         int64_t cin,                  // 本块实际通道数（<= nb，尾块收缩）
                         int64_t oh, int64_t ow,
                         int64_t oh_stride, int64_t ow_stride,
                         void* epilogue,               // spe_epilogue_params_t<float>*（bias/clip）
                         void* pad);                   // [cin] 逐通道窗口填充值；nullptr=字面 0
// spe_pool2d_avg_nc 同构，尾部多 int64_t count_include_pad，无 weight/epilogue/pad；
// spe_pool2d_max_nc 无 epilogue。arity：dw 14 / avg 12 / max 11。
```

### 输入契约（tap 语义）

- `weight` 是**一个 padded `[kh, kw, nb]` 通道块**（packed weight 的逐块平面，尾块补零）：
  kernel 的 weight tap 步长是模板 `nb`、只读每 tap 前 `cin` 个通道。尾块按 `cin` 步长或按
  `c_count` 截断拷贝都会把 tap 交错排错（144=4×32+16 通道形状曾因此整尾块算错）。
- tap `(ohi, khi, kwi)` 读行 `ohi*sh + khi*dh`、列 `owi*sw + kwi*dw`；**有效**当且仅当行指针
  非 null 且列落在 `[valid_w_begin, valid_w_end)`。kernel 从行基址偏移
  `(col − valid_w_begin) * iw_stride` 取数——`input_rows[i]` 指向该行 `valid_w_begin` 列的元素。
- 无效 tap 绝不触碰行表内存：dwconv 的贡献是 `pad == nullptr ? 0 : pad[c]`（`pad` 是
  conv 算子 pad 槽解析出的逐通道窗口填充值，调用前按当前全局通道起点定位。
  `nullptr` 表示存储值零，INT8 的实域零按输入零点填充）。avg 计 0（`count_include_pad==1` 时仍计入除数
  `kh*kw`，`==0` 时除数是**本输出位置的有效 tap 数**，零 tap 窗写 0）；max 忽略
  （浮点全 padding / 全 NaN 窗得到 `-infinity`，整数得到 dtype minimum）。
  浮点 max 忽略与数值比较的 NaN，`+0` 优先于 `-0`，与 ND reduction 契约一致。
- kernel **不接收任何 residency 信息**：DDR group-boundary tensor 与 TCM scratch 都由
  caller（lowering）在原 allocation 上直接构造同一种行表。`ih`/`ih_stride` 与 `row_offsets`
  从 ABI 中删除。
- dilation（`dh`/`dw`）是模板参；selector 以完整有效几何键控，膨胀调用不会落到 dense-tap 实例。
- int8 MaxPool 复用同一 arity-11 ABI。NB32/NB128 的 2x2/s2、3x3/s1、3x3/s2、
  5x5/s1、5x5/s2、7x7/s2（dilation1）和 3x3/s1/dilation2 在 RVV 上选择
  `spekernel_ext::rvv`；其他请求保持 scalar extension fallback。行表与调度不变，
  max 保留输入编码，输出编码转换仍由后续公共 requant 调用完成。

### direct row table 与 FeatureSource（lowering 侧）

- `FeatureSource{kDdr,kTcmScratch}` 只记录输入 residency：前者是 group-boundary tensor，后者是
  group-local producer scratch。search 将 source 随 solved loop plan 一起 stamp；lowering 的
  `ResolveFeatureSource` 只校验 stamp 与实际 residency/topology 一致，不用它选择执行变体。
- **kDdr 与 kTcmScratch 都是 direct**：lowering 在原输入 allocation 上构造行表，**零** feature
  copy、零 feature temp、零额外 TCM 占用，也不存在 frame/line-buffer staging variant；行表按
  窗口语义设置 null 行与有效列范围。
- **kTcmPrepared 作 feature 输入** fail-loud（enforce）。
- 行表容量静态（`std::array<const T*, N>`）：一个指针指一行 `[W, C]` 输入，N 由调用的
  **输出行宏步**决定，`N = (h_tile-1)·sh + (kh-1)·dh + 1` 可超过 kernel h。
  实际计算仅访问尾部收缩后需要的行。生成代码经
  调用点构造的 `std::array<const T*, N>` 临时量经 `.data()` 交出 decayed
  `const T* const*`（prvalue 生命周期覆盖含 kernel 调用的整个 full-expression，
  无共享槽可被后续调用覆写）；
  行指针是**短路条件表达式**（`cond ? ptr : nullptr`）。行超出图像或有效列区间为空时
  返回空指针，避免构造越界地址。

### 实现（scalar / RVV）

- scalar（`src/spine_kernel_ext/src/scalar/*_v2.cc`）：语义参考实现（正确性 oracle），
  每 tap 标量有效性判定；avg 以 float 累积（fp16 经 float 边界转换，逐步舍入不偏置均值）。
- RVV（`src/spine_kernel_ext/src/rvv/*_v2.cc`，设计 §10）：
  - **interior 快速路径**（全触达行非 null + `valid_w_begin==0` + `valid_w_end>=required`）：
    无检查 tap 循环；pool max/avg 在列格点对齐（`sw % dw == 0` 且 `sw/dw < kw`）时**相邻输出列
    共享 tap 列**（union 列各加载一次喂双累加器，v1 kernel 的共享加载）；dwconv 沿用 v1 多输出
    ConvBlock 形态（W 块基址折入 `w_base`）。fp16 加宽到 f32 累积（`vfwcvt/vfwmacc`）。
  - **hybrid 路径**（dwconv，整调用不满足 interior 时的逐位置切分）：密集性是逐输出位置的
    性质——列 `owi` 密集 iff tap 列跨度 ⊆ `[valid_w_begin, valid_w_end)`，行 `ohi` 密集 iff
    行表项全非空。每行密集中段走 interior 的列级联（行指针重定基 `-valid_w_begin*iw_stride`），
    仅边界列与 null 行落 edge。SAME padding 下编译器折叠的整行调用恒不满足整调用 interior
    （`valid_w_begin>0`），此路径是 dwconv 恢复与 default impl 持平的关键。
  - **edge 路径**：每 `(khi, owi)` 的有效 kwi 区间由 `[valid_w_begin, valid_w_end)` **算术推导**
    （`TapLower`，khi 循环按模板参展开、kwi 循环直接寻址——无 tap 数组、无依赖加载链）；
    avg 除数按 count 模式逐位置，零 tap 窗写 0。
- artifacts：三个 v2 selector 各挂 kRvv 表（与实例化面逐项镜像，dh/dw 入键）+
  `RetainRvvExtensionKernels` retain 条目；无 RVV 的 arch 回落 scalar v2 参考——
  **绝不**回落到 v1 dense-frame kernel（其 ABI 编译器已不再发射）。

### ir::Call

- lowering（`LowerDwConv` / `LowerWindowPool`）装配 v2 参数序列（dw 14 / dw_common 20 /
  avg 12 / 量化 avg 16 / max 11）。固定几何属性为
  `{name_space=spekernel_ext, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type}`。
  Avg 和 Max 均使用 `NONE`。DW 的 bias 和裁剪上下界由 epilogue 参数块提供，
  最后一项是 pad 指针。DW 通用版本把六个几何参数放在这两项之前。

---

## spe_conv2d_dw_nc（kernel-ext，v1 legacy）

> **legacy 兼容面**：编译器路径已全部迁移到 v2 行表 ABI（见上节），本 kernel 与其
> `row_offsets` 参数只为已存在的 v1 生成物保留（kernel_abi 注册表条目仍在）；
> artifact selector 对新代码不再解析到这里。`WindowRowOffset` 位于内部实现头
> `src/spine_kernel_ext/src/spe_kernel_ext_common_inner.h`。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t epilogue_type>
void spe_conv2d_dw_nc(void*    in,       // [ih, iw, cin] 感受野（dense 帧或环形行缓冲）
                      void*    weight,   // [kh, kw, cin] 当前 ci 块的 packed weight
                      void*    out,      // [oh, ow, cout] 全量输出（base 已偏移到 (n,h,wi*mb,ch_start)）
                      int64_t  ih, int64_t iw, int64_t cin,   // cin 是运行时实际块大小（<= nb）
                      int64_t  oh, int64_t ow,
                      int64_t  ih_stride, int64_t iw_stride,  // 输入 H/W 元素 stride（gather 空间）
                      int64_t  oh_stride, int64_t ow_stride,  // 输出 H/W 元素 stride（write 空间）
                      const int64_t* row_offsets,             // null = 线性行；否则环形行偏移表
                      void*    epilogue);                     // spe_epilogue_params_t<float>*
```

### ref

```cpp
kHasBias = epilogue_type & 8; kHasClip = epilogue_type & 128
row_off(khi) = row_offsets ? row_offsets[khi] : khi*ih_stride   // WindowRowOffset
for ohi in [0, oh):
    for owi in [0, ow):
        in_row_base = ohi*sh*ih_stride + owi*sw*iw_stride   // 行缓冲模式 oh==1，ohi 项为 0
        for c in [0, cin):
            acc = 0
            for khi in [0, kh):
                for kwi in [0, kw):
                    acc += in_t[in_row_base + row_off(khi) + kwi*iw_stride + c] *
                           w_t[(khi*kw + kwi)*cin + c]
            if kHasBias && epilogue->AddBias.bias: acc += bias_t[c]
            if kHasClip: acc = max(acc, 0)
            out_t[ohi*oh_stride + owi*ow_stride + c] = acc
```

- 输入是 `spe_tile_cpy_nc` 已把 pad/halo 边界解析成零的 **dense 感受野**，kernel 内无边界检查。
- gather（`ih_stride/iw_stride`）与 write（`oh_stride/ow_stride`）**彻底解耦**——input full +
  output tile 的错位只影响 caller 传入的 stride/base，不影响 loop body（不再有单 `mz` 双重身份）。
- `nb` 是 per-vector 通道块模板参（为未来 dtype/target 特化向量化铺路）；`cin`（runtime）是本次块
  实际通道数（<= nb，尾块 caller 已 clamp）。
- **`row_offsets`（行缓冲滑窗，行缓冲 staging 变体 B）**：null 时行寻址线性（帧驻留，现状）；
  非 null 时窗行 `khi` 读 `in + row_offsets[khi]`。lowering 折入轮转
  `((h*sh − pad + khi) mod kh) · row_stride`（双 mod 保证图像顶 pad 为负时槽号非负），并把
  `wi` 块列偏移折进 `in` 基址。行缓冲模式每 call 算 1 行（`oh == 1`），H 循环在生成代码里。
  变体裁决（帧驻留 vs 行缓冲）由 loop-schedule solver 的 cost model 做（见
  `loop_schedule.md` §7.2），不在 ABI 层硬开关。

### ir::Call

- lowering（`DwConvOp`）：显式装配全部 14 个 runtime 参数（`ih/iw/cin/oh/ow` 与四 stride
  是元素单位标量，bias/clip 走尾部 epilogue 指针，行缓冲模式传 `std::array<int64_t,kh>`
  偏移表、帧驻留传字面 0 即 null）：
  `read = [feature_tmp(+列偏移), weight_tmp, out+out_base, ih, iw, cin, oh, ow,
  ih_stride, iw_stride, oh_stride, ow_stride, row_offsets, epilogue]`、
  `write = [out, out_base]`，
  attr `{name_space=spekernel_ext, dtype, nb, kh, kw, sh, sw, epilogue_type}`（模板参）。
- codegen 只查注册表选 `arch_space`/模板并渲染 `reads`：
  ```cpp
  spe_conv2d_dw_nc<T, nb, kh, kw, sh, sw, epilogue>(feature_tmp + col_off, weight_tmp,
                                                    out + out_base,
                                                    ih, iw, cin, oh, ow,
                                                    ih_stride, iw_stride, oh_stride, ow_stride,
                                                    row_table /* 或 0 */, &dwconv_epi_<id>)
  ```
- epilogue 是不可变链：init 链（`AddBias.bias = bias` 基址 + clip 边界）被调度到所有循环
  之外，ci 循环内的 `epilogue_update` 重赋 `AddBias.bias = bias + ci*nb`。bias 若被
  group_prepare 段预备进 TCM（见下节 residency 契约），`AddBias.bias` 直接指向 TCM 缓冲——
  epilogue 值按 tensor 引用渲染（alloc pass 后是 `shared_buffer + offset` 局部指针），
  纯地址切换，无 ABI 变化。

---

## spe_tile_cpy_nc（kernel-ext，v1 legacy helper）

> **legacy helper**：此 ABI/ref 为旧 v1 dense-frame 生成物保留。当前 `LowerDwConv` /
> `LowerWindowPool` 对 `kDdr` 与 `kTcmScratch` 都直接在原输入上构造 v2 row table，均不发射
> `spe_tile_cpy_nc`。本节后续 lowering/codegen 形态只描述 legacy generated artifact。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_tile_cpy_nc.h
template <typename T, size_t rank>           // 当前只支持 rank == 2
void spe_tile_cpy_nc(const T* in,            // NHWC base，已偏移到通道块起始 ch_start
                     T*       out,           // dense [tile_size..., out_channel]
                     const T* pad,           // 标量 pad 值（nullptr -> 0）
                     int64_t  in_channel,    // 全量输入通道数
                     int64_t  out_channel,   // 输出通道数（== c_count，尾块可能 < nb）
                     std::array<int64_t, rank> in_size,     // 输入空间 extent（元素）
                     std::array<int64_t, rank> in_stride,   // 输入空间 stride（元素）
                     std::array<int64_t, rank> tile_start,  // 窗口起点（可为负，halo）
                     std::array<int64_t, rank> tile_size);  // 窗口 extent
```

### ref

```cpp
pad_val = pad ? pad[0] : T{0}
for h in [0, tile_size[0]):
    gh = tile_start[0] + h
    for w in [0, tile_size[1]):
        gw = tile_start[1] + w
        ok = 0 <= gh < in_size[0] && 0 <= gw < in_size[1]
        src = ok ? in + gh*in_stride[0] + gw*in_stride[1] : nullptr
        dst = out + (h*tile_size[1] + w)*out_channel
        for c in [0, out_channel): dst[c] = ok ? src[c] : pad_val
```

- 在 v1 dense-frame 路径中，它是「gather 与 compute 分离」的数据搬移原语：把带 pad 的 halo
  感受野 dense 拷进连续 scratch，供旧 dwconv / window-pool kernel 无边界检查地读取。
  `tile_start` 可为负（`-pad`）。
- `in` 已偏移到通道块起始（caller 传 `input + ch_start`），`in_stride` 用全量 tensor 的物理
  stride（`iw*cin` / `cin`），所以从该偏移取通道段仍正确。元素单位指针运算，不分支 local/global。

### ir::Call（v1 legacy generated artifact）

- 旧 v1 lowering（dwconv / window pool 共用）显式装配全部 9 个 runtime 参数：
  `read = [in+in_ch_off, feature_tmp, 0 /*pad=nullptr*/, in_channel, out_channel,
  {in_h, in_w}, {in_h_stride, in_w_stride}, {h_start, w_start}, {kh, tile_w}]`、
  `write = [feature_tmp]`，attr `{name_space=spekernel_ext, dtype, rank=2}`。
- codegen 只查注册表选 `arch_space`/模板并渲染 `reads`：
  ```cpp
  spe_tile_cpy_nc<T, 2>(in + in_ch_off, feature_tmp, nullptr, in_channel, out_channel,
                        std::array<int64_t, 2>{in_h, in_w},
                        std::array<int64_t, 2>{in_h_stride, in_w_stride},
                        std::array<int64_t, 2>{h_start, w_start},
                        std::array<int64_t, 2>{kh, tile_w})
  ```

---

## spe_pool2d_avg_nc / spe_pool2d_max_nc（kernel-ext，v1 legacy）

> **legacy 兼容面**：同 `spe_conv2d_dw_nc` —— 编译器只发射 v2；此处保留 v1 ABI 的
> 语义记录（含 avg `divisor = kh*kw` 的 include-pad 假设——v2 才有 exclude-pad 除数）。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_pool2d_avg_nc.h / spe_pool2d_max_nc.h
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t epilogue_type>
void spe_pool2d_avg_nc(void* in, void* out,          // 特化形式（dense 感受野 + 元素 stride）
                       int64_t ih, int64_t iw, int64_t cin, int64_t oh, int64_t ow,
                       int64_t ih_stride, int64_t iw_stride, int64_t oh_stride, int64_t ow_stride);
template <typename T>
void spe_pool2d_avg_nc_common(void* in, void* out,   // 通用形式（几何全 runtime，含 epilogue）
                              int64_t ih, int64_t iw, int64_t cin,
                              int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                              int64_t oh, int64_t ow,
                              int64_t ih_stride, int64_t iw_stride,
                              int64_t oh_stride, int64_t ow_stride, size_t epilogue_type);
// spe_pool2d_max_nc / spe_pool2d_max_nc_common 同构，avg→max
```

### ref

```cpp
// avg
divisor = kh*kw
for ohi, owi, c:
    acc = 0
    for khi, kwi: acc += in_t[in_row_base + khi*ih_stride + kwi*iw_stride + c]
    out_t[ohi*oh_stride + owi*ow_stride + c] = acc / divisor

// max
for ohi, owi, c:
    acc = numeric_limits<T>::lowest()
    for khi, kwi: acc = max(acc, in_t[in_row_base + khi*ih_stride + kwi*iw_stride + c])
    out_t[ohi*oh_stride + owi*ow_stride + c] = acc
```

- 与 dwconv 同一契约：输入是 `spe_tile_cpy_nc` 的 dense 感受野，gather/write 靠 stride 解耦。
- avg 的 divisor 是 `kh*kw`（inclusive），padding tap（tile_cpy 零填充）贡献 0；max 从
  `lowest()` 起步，零填充不影响结果。

### ir::Call

- lowering（`LowerWindowPool`）：显式装配全部 11 个 runtime 参数：
  `read = [feature_tmp, out+out_base, ih, iw, cin, oh, ow, ih_stride, iw_stride,
  oh_stride, ow_stride]`、`write = [out, out_base]`，
  attr `{name_space=spekernel_ext, dtype, nb, kh, kw, sh, sw, epilogue_type}`
  （avg → MINMAXCLIP=128，max → NONE=1）。
- codegen 只查注册表选 `arch_space`/模板并渲染 `reads`（`spe_pool2d_{avg,max}_nc`
  注册表各一条，按 func_name 区分）：
  ```cpp
  spe_pool2d_avg_nc<T, nb, kh, kw, sh, sw, epilogue>(feature_tmp, out + out_base,
                                                      ih, iw, cin, oh, ow,
                                                      ih_stride, iw_stride, oh_stride, ow_stride)
  ```

---

## spe_resize2d_linear_nc / spe_resize2d_nearest_nc（kernel-ext）

TileCompiler registers only `pd_op.resize2d` and `LowerResize2d`.
The shared frontend and Default also support `resize1d` / `resize3d`; these
have no TileCompiler lower. See [the dimension-family contract](../okf-helper/references/resize.md).

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize2d_linear_nc(void* in, void* out, int64_t cin,
                            std::array<int64_t,2> i_full,    // 全局输入范围 (H,W)：scale 分子 + 全局语义帧
                            std::array<int64_t,2> o_full,    // 全局输出范围 (H,W)：scale 分母
                            std::array<int64_t,2> i_view,    // 输入视图范围 (H,W)：本调用 clamp 域
                            std::array<int64_t,2> i_origin,  // 视图在全局 src 坐标系原点
                            std::array<int64_t,2> o_start,   // 输出块在全局 dst 坐标系原点
                            std::array<int64_t,2> o_size,    // 输出块范围 (oh, ow)
                            std::array<int64_t,2> i_stride,  // 输入物理 H/W stride（元素单位）
                            std::array<int64_t,2> o_stride); // 输出物理 H/W stride（元素单位）
// spe_resize2d_nearest_nc 同构，多一个模板参 spe_resize2d_nearest_mode（FLOOR /
// ROUND_PREFER_FLOOR）。`cin` 是本块实际通道数（<= nb，尾块由调用方收缩）。
```

**直连 gather 契约**（与当前 v2 dwconv/pool 一样不做 feature staging，但不使用 row table）：
kernel 一次调用完成整个输出块，dst→src 坐标变换在 kernel 内做，无 staging、无 padding。
输入是「视图」（范围 + 全局原点 + 物理 stride），输出是「块」（范围 + 全局原点 + 物理
stride），四种 tile 帧全部零接口变更表达：

| 场景 | `in` 基址 | `i_view` / `i_origin` | `out` 基址 | `o_start` / o_stride |
|---|---|---|---|---|
| 双全局（standalone） | 全局张量 + ch 偏移 | `i_full` / `{0,0}` | 全局张量 + 块偏移 | 块全局原点 / 张量 stride |
| 输入局部（producer scratch） | scratch 基址 + ch 偏移 | scratch 范围（含 halo）/ producer tile 原点 − halo_before | 全局张量 + 块偏移 | 块全局原点 / 张量 stride |
| 输出局部（写 scratch 供下游） | 全局张量 + ch 偏移 | `i_full` / `{0,0}` | scratch 基址 | 块全局原点 / scratch stride |
| 双局部（组内中间算子） | producer scratch | scratch 范围/原点 | consumer scratch | 块全局原点 / 各自 scratch stride |

两条契约规则：**clamp 域 = `i_view`**（边缘块的视图原点在图像边界处裁剪，局部 clamp ==
全局 clamp；内部块 clamp 永不触发）；**覆盖责任在调用方**（`i_view` 必须覆盖本输出块
gather 范围，linear 含 `floor+1` tap；融合场景由 halo 传播机制保证）。

### ref

```cpp
// 精确 int64 有理数坐标（无浮点），对任意 (i_full, o_full) 正确：
asymmetric : num = dst * i_full,                  den = o_full
half_pixel : num = (2*dst + 1)*i_full - o_full,   den = 2*o_full
q = floordiv(num, den)                            // 负数安全（half_pixel 低边会出负）
// linear taps（ONNX 边缘语义：越界取边界值，双 tap 塌缩时 blend 退化为边界像素）：
l0 = clamp(q   - i_origin, 0, i_view-1);  l1 = clamp(q+1 - i_origin, 0, i_view-1)
frac = float(num - q*den) / float(den)            // 仅作 blend 权重（值域 <= 2^24，f32 精确）
out  = (1-fh)(1-fw)*in[l0,w0] + (1-fh)fw*in[l0,w1] + fh(1-fw)*in[l1,w0] + fh*fw*in[l1,w1]
     // float 累加、T 上单次回写；整型 T 用 std::round（int8 linear）
// nearest 索引：
floor              : floordiv(num, den)
round_prefer_floor : floordiv(2*num + den - 1, 2*den)   // ties→floor（半下调）
```

- legacy 的 scale 约束（整数 1..32 上采样 ∪ 0.5 下采样）是**策略层路由门槛**，不是
  kernel 正确性约束。
- 实例化：scalar 18（linear 3 dtype × 2 coord；nearest × 2 nearest_mode）；rvv 16
  （linear 仅 float/fp16——int8 linear 的 i8→f32 转换链得不偿失，留在 scalar artifact；
  nearest 全 dtype——纯通道搬运）。

### ir::Call

- `pd_op.resize2d` 由 `LowerResize2d` 直接调用已有 kernel-ext ABI：
  `read` 11 参（每个 `std::array` 计 1 参），attr
  `{name_space=spekernel_ext, dtype, nb, coordinate_mode[, nearest_mode]}`，
  模板渲染（coord/nearest 渲染为限定枚举 token，未知值 fail-loud）：
  ```cpp
  spe_resize2d_linear_nc<T, nb, spe_resize_op_coordinate_mode::COORDINATE_MODE_*>(
      in + ch_off, out + out_base, cin,
      MakeSpeArray{i_full}, MakeSpeArray{o_full}, MakeSpeArray{i_view}, MakeSpeArray{i_origin},
      MakeSpeArray{o_start}, MakeSpeArray{o_size}, MakeSpeArray{i_stride}, MakeSpeArray{o_stride})
  ```
- 当前 lower 支持 NHWC、常量四维 `scales` 的空间整数上采样；N/C scale
  必须为 1，H/W scale 可不同。导入时验证 scale 与静态输出形状一致，再将 geometry
  保存在 `out_shape`，移除运行时 scales/ROI 占位。`linear` / `nearest` 均支持
  `asymmetric`、`half_pixel`；nearest 支持 `floor`、`round_prefer_floor`。未提供属性时
  遵循 ONNX 的 nearest / half_pixel / round_prefer_floor 默认值。动态 scales、sizes
  输入、分数缩放、antialias、axes 子集和其他坐标模式尚未接入此 lower。
- 元素类型来自输入张量（`spe.dtype`），因此 QDQ 融合把 nearest Resize 的载荷搬到 i8
  之后，这里直接派发 int8 实例：nearest 为 rvv（纯通道搬运），linear 的 int8 实例只有
  scalar 参考实现，且其结果与 f32 往返是不同的舍入，因此 linear 的边界不由前端搬移。
  Q/DQ 只加在 Resize 之外，operator 本身没有量化参数操作数。
- 外层 `For` 遍历 batch、输出行和 NB32 通道块；每次调用覆盖该行的有效 W 段，`cin`
  按通道尾块收缩。输入/输出指针偏移以及 H/W stride 均为元素单位。`o_start` 使用
  输出全局坐标，不能以线程局部坐标替代；scratch 输出范围在全局图像边界处裁剪。
- `Resize2dSpmdParallelInterface` 将输入 H/W 固定为完整图像，N/C 跟随输出 tile；通过
  `RequiresBoundaryFeatureInput` 保留 DDR 输入边界，输出仍可切分并供后继算子融合。
  因此当前 lower 不依赖整数仿射 halo 传播来表达有理数插值范围，也无需 feature
  staging 或 receptive-field row table。上表的局部输入 ABI 能力尚未用于生产 lower。
- `TileCompilerE2EResizeTest` 使用共享 `BuildResizeSingleOp` 与 `DescribeResizeCase`
  （builder 与数值 oracle 的单一真源），以独立插值参考值覆盖 linear/half_pixel 与
  nearest/asymmetric 两个典型几何：多 batch、通道尾块、1/2/4/8 线程字节一致。
  `SupportsResize` 只接受 f32/f16 且要求输出 dtype 等于输入 dtype，所以**原生** int8
  Resize 不会被 TileCompiler 接管；三种不支持的插值/坐标/舍入组合由
  `TileCompilerFrontendResizeTest` 断言后端不予接管。QDQ 形态（ONNX 侧仍是 f32，
  量化只在导入后的程序里）由同一 fixture 的 qdq 变体覆盖：nearest/asymmetric 的
  DQ-Resize-Q 经前端搬运成 i8 Resize，e2e 以整数参考零容差比对；linear 的边界不搬移，
  由 `TileCompilerFrontendResizeTest.QdqPayloadTransportsThroughNearestResizeOnly` 钉住。

---

## spe_conv2d_dw_pack_weight（kernel-ext）

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T>
void spe_conv2d_dw_pack_weight(void* weight,   // [ic, kh, kw]
                               void* packed,   // [nc, kh, kw, nb]
                               int64_t ic, int64_t kh, int64_t kw, int64_t nb);
```

### ref

```cpp
nc = ceil(ic / nb)
for b in [0, nc):
    for khi in [0, kh):
        for kwi in [0, kw):
            for c in [0, nb):
                cc = b*nb + c
                packed[((b*kh + khi)*kw + kwi)*nb + c] = cc < ic ? weight[cc*kh*kw + khi*kw + kwi] : 0
```

- depthwise 权重转置+分块 `[IC,KH,KW] → [NC,KH,KW,NB]`，供 `spe_conv2d_dw_nc` 消费。**无 mmt4d
  blocking**（depthwise 无跨通道规约，`nb` 只是 channel 分块，尾块零填充）。注意 ONNX 的
  depthwise weight 常是 rank-4 `[ic, 1, kh, kw]`，pack op
  在 PIR 层把它当 `[ic,kh,kw]`（第二维 == 1）处理。

### ir::Call

- lowering（`LowerConv2dDwPackWeight`，init 路径）：显式装配全部 6 个 runtime 参数：
  `read = [weight, packed, ic, kh, kw, nb]`、`write = [packed]`，
  attr `{name_space=spekernel_ext, dtype}`。
- codegen 的 `SpineTileCompilerInit` 段用同一结构化渲染器（HostArch）；目标指针
  已由公共 prologue 按常量 arena 的规划偏移绑定：
  ```cpp
  spe_conv2d_dw_pack_weight<T>(const_cast<void*>(weights[<weight_idx>]),
                               constant_buffer[<index>], ic, kh, kw, nb)
  ```

---

<a id="spe_memcpy2d"></a>
## spe_memcpy2d（scalar / rvv）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memcpy2d.cc
template <size_t element_bytes>
void spe_memcpy2d(void* in, int64_t in_offset, int64_t in_stride_0,
                  void* out, int64_t out_offset, int64_t out_stride_0,
                  int64_t n, int64_t c);
```

### ref

```cpp
input_ptr  = in + in_offset;  output_ptr = out + out_offset
copy_size = c * element_bytes
for i in [0, n):
    spe_memcpy(output_ptr, input_ptr, copy_size)
    input_ptr += in_stride_0; output_ptr += out_stride_0
```

- 2D 按行 memcpy（字节单位）：`n` 行、每行 `c` 元素，行 stride 各自 `in_stride_0`/`out_stride_0`。
- dwconv 不再用 memcpy2d 取权重块：packed weight 现为 `[NC,KH,KW,NB]` 分块布局，channel block
  是连续的 `[KH,KW,NB]` 平面，conv 体直接用 `spe_memcpy` 拷贝（见 `spe_conv2d_dw_pack_weight`）。

### ir::Call

- lowering（`DwConvOp` weight 块）：显式装配全部 8 个 runtime 参数：
  `read = [weight, in_offset, in_stride0, weight_tmp, 0, out_stride0, kh*kw, c_count]`、
  `write = [weight_tmp]`，attr `{name_space=spekernel, dtype}`。
- codegen 只查注册表选 `arch_space`/模板并渲染 `reads`：
  ```cpp
  spe_memcpy2d<element_bytes>(weight, in_offset, in_stride0, weight_tmp, 0, out_stride0, kh*kw, c_count)
  ```

---

<a id="spe_unary"></a>
## spe_unary（公共 scalar / rvv）

Legacy public ABI reference; current TileCompiler emits [ext 2D calls](#pointwise-2d).

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_unary.cc
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary(MEMREF_ARGDEF_STRIDEN(in_type,  in,  1),
               MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
               int64_t size,
               void* config);   // spe_unary_config*，仅 clip/leaky 等参数化 op 非 null
```

### ref

```cpp
for i in [0, size):
    in_val  = in_ptr[i]
    out_val = out_ptr[i]
    Relu:      out_val = max(0, in_val)
    Tanh:      out_val = tanh(in_val)
    Sigmoid:   out_val = 1/(1+exp(-in_val))
    Exp:       out_val = exp(in_val)
    Clip:      out_val = clamp(in_val, cfg->parameters.Clip.minimum, cfg->parameters.Clip.maximum)
    HardSigmoid: out_val = clamp(cfg->parameters.HardSigmoid.alpha * in_val
                                 + cfg->parameters.HardSigmoid.beta, 0, 1)
    HardSwish: out_val = in_val * clamp(cfg->parameters.HardSigmoid.alpha * in_val
                                        + cfg->parameters.HardSigmoid.beta, 0, 1)
    out_ptr[i] = out_val
```

`op` 枚举（`spe_unary_op`，`spe_kernel_op_types.h`）：
`Relu/LeakyRelu/Tanh/Sigmoid/Clip/HardSigmoid/Swish/HardSwish/Exp/…`。

### ir::Call

- Historical public 1D call assembly (8 reads; current lowering uses the 2D ABI above):
  `read = [in, in_offset, in_bytes, out, out_offset, out_bytes, size, config]`、
  `write = [out, out_offset]`，attr `{name_space, dtype, semantic=op->name()}`——
  普通浮点 unary（含 Sigmoid/Swish）的 `name_space` 为 `spekernel`。
  `config` 是嵌套的 `spe_unary_config` IR 值（clip 带 min/max 两个显式标量表达式；tensor bound 的 Load 包含该 storage 自己的元素偏移，swish 固定
  alpha=1，hard_sigmoid 带 slope/offset，hard_swish 固定 alpha=1/6、beta=0.5；GELU 显式携带 precision_mode），普通 unary 用
  `0` 占位（渲染为 nullptr）。
- codegen 渲染 `reads`；参数化 unary 的 config 渲染为
  `mlir::speir::SpineTemp(mlir::speir::MakeSpineUnaryConfig(op, minimum, maximum, alpha, beta, precision_mode))`
  （按值构造的临时量经转发引用物化取指针——prvalue 生命周期覆盖含 kernel 调用的
  full-expression；`spe_unary` 的 config 参数是 `void*`，需要非 const 指针）。最后一个实参是该
  site 请求的实现选择：**量化（i8→i8）site 传 1，其余一律传 0**。理由见下：
  ```cpp
  spe_unary<T, T, spe_unary_op::Sigmoid>(in, in_offset, sizeof(T), out, out_offset, sizeof(T), size, nullptr)
  // clip:
  spe_unary<T, T, spe_unary_op::Clip>(in, in_offset, sizeof(T), out, out_offset, sizeof(T), size,
                                      mlir::speir::SpineTemp(mlir::speir::MakeSpineUnaryConfig(
                                          spe_unary_op::Clip, min_value, max_value, 1.0f, 0.0f)))
  // hard sigmoid:
  spe_unary<T, T, spe_unary_op::HardSigmoid>(in, in_offset, sizeof(T), out, out_offset, sizeof(T), size,
      mlir::speir::SpineTemp(mlir::speir::MakeSpineUnaryConfig(spe_unary_op::HardSigmoid, 0.0f, 0.0f, slope, offset)))
  ```
  `SpineTemp` / `MakeSpineUnaryConfig` 定义在生成源 include 的
  `spacemit_epc_core.h`，codegen 只发射全限定调用。

### `precision_mode`：量化 site 取表实现

`spe_unary_config.precision_mode` 是同一算子的两种实现之间的选择，含义**按算子而定**，只有定义了它
的算子可以收到非 0 值：

- **量化整数算子**（sigmoid / swish / gelu）：库先把该算子自己的逐元素多项式在每个 int8 码上求一遍、
  建成 256 项表，再按码 gather。所以对 i8→i8 site，`1` 与 `0` **逐位相同**，只是内层循环从每 VLEN
  约 45 条向量指令降到约 7 条。这就是 DefaultImpl 侧
  （`src/backend/default_legacy/impl/spine_compute_unary_impl.cc`）在量化 Sigmoid/Swish/Gelu 上设它的原因，
  也是 TileCompiler 必须一致的部分：**量化 site 一律传 1**，否则整网每个激活都退回逐元素路径
  （实测占比见该次评估的 run 记录）。
- **f16/f32 算子**：`precision_mode` 在两种**不同的近似**之间选择（例如高/低精度 exp），不是「更快的
  等价实现」，因此非量化 site 必须保持 0。codegen 不做算子名单判断，只渲染 lowering 给出的值；哪一类
  site 传 1 由 `LowerElementwise` 决定（见 `tile_op_strategy.h` 的 `kSpeUnaryTableMode`）。

Floating `GeluErf` must receive an explicit mode-0 config. The RVV kernel's
null-config default is mode 1, which selects QuickGELU (`x*sigmoid(1.702*x)`)
and changes the model's activation. `approximate="tanh"` still selects GeluTanh;
that kernel ignores the config. CodeGen renders the requested mode without
selecting numerical policy.

HardSigmoid/HardSwish 的 f16/f32 构件已位于标准 `spekernel` artifact 表；两者都使用
`parameters.HardSigmoid.alpha/beta`。HardSwish lowering 总是显式传 `1/6, 0.5`，不依赖 kernel
对 null config 的隐式默认行为。

<a id="spe_unary-精确族-sigmoidswish-spekernel_ext"></a>
### spe_unary 精确族（Sigmoid/Swish × f32/f16，`spekernel_ext`）

**Current route**: the historical precise `spe_unary` instances below are
retained but are not selected by `SelectSpeUnary2DNs`. `LowerElementwise` and
`LowerSEModule` use `spekernel_ext::spe_unary_2d`, which preserves the public
scalar/RVV arithmetic. The measurements below describe the historical precise
family only, not the new 2D numerical contract.

**为什么**：第三方 rvv sigmoid/swish 内核（f32/f16）用裸 `vfrec7.v`（7 位倒数估计，无牛顿精化）+ 错误应用的
Cody-Waite 低次项，输出含 ~1e-3 级相对误差；EfficientNet 的 dw 卷积权重和（Σ|w|~325）将其放大 50-300×，
是 effb0_f32/f16、effb1_f32 共 9 个 acc FAIL 配置的根因。ext 内核保留第三方 exp 多项式，仅修两处：范围缩减
改为正确的两步 Cody-Waite（`z + k*ln2_lo`），倒数改为 `vfrec7` + **两步牛顿精化**（每步一条 vfnmsac + 一条
vfmacc，~1/2 ulp/步，两步落到 ~1 ulp；一步只有 2^-14，不够）。实测（qemu rv64）：

| 内核 | ext 最大误差 | 第三方 rvv 最大误差 | 改善 |
|---|---|---|---|
| sigmoid f32 | 8.6e-8（≤3 ulp） | 2.14e-3 | ~25000× |
| swish f32 | 1.24e-6（≤4 ulp，多一次乘法舍入） | 1.33e-3 | ~1000× |
| sigmoid/swish f16 | 对双精度参考 ≤1 ulp（全 f16 域密集扫描） | — | — |

scalar 构件是 double + `std::exp` 参考实现（x86 路径与非 RVV 回退），与第三方 scalar 语义对齐。

**config 契约**：ext `spe_unary` 与第三方 OP_DECL_UNARY 逐参一致（8 个 runtime 参数，含 `void* config`）。
Swish 从 `spe_unary_config::parameters.Swish.alpha` 读 α，config 为 null 时默认 1.0；Sigmoid 的浮点构件忽略
config（下译传 nullptr 占位），其**量化**构件的 `precision_mode` 见
[spe_unary（公共 scalar / rvv）](#spe_unary) 的 `precision_mode` 小节。当前下译的 swish config 由 codegen `EmitUnaryConfigExpression` 渲染为
`mlir::speir::MakeSpineUnaryConfig(spe_unary_op::Swish, 0.0f, 0.0f, 1.0f, 0.0f)` —— **α 恒为 1.0 且在 codegen 硬编码**：
「α≠1 的 swish」目前不存在于 tile 下译发射面，若将来引入（模型带可学习 β），必须打通 config 的 α 通路，
否则会静默按 α=1 计算。

**f16 NaN 语义（与第三方 rvv 的三处刻意偏离，对齐双精度参考）**——逐位对齐基线时注意，这些差异是刻意的：
1. `|x|` 截断用 masked merge 而非 `vfmin`（minNum 会吃掉 NaN lane）：**sigmoid(NaN)=NaN**，不是数值结果；
2. 负支路在 cutoff 外冲零：`sigma(-Inf)=0` 精确、`swish(-Inf)=NaN`（与双精度参考一致）；
3. f16 swish 饱和到 ±65504 保留**饱和前**乘积的 NaN mask：**swish(NaN)=NaN**（第三方的 vfmin/vfmax 会把
   NaN 夹成数值）。
另：f16 swish 尾部饱和 ±65504 与第三方对齐；ext **scalar** 构件不饱和（double→f16 store 直接产出 ±Inf，与
第三方 scalar 一致）——同一 op 在 scalar/rvv 构件间有此已知尾差。

**QuickGelu 注记**：α≠1 场景（QuickGelu α=1.702）第三方复用 swish 内核（`spe_unary_inner_kernel.h:1486`），
但 tile 下译不发射 quickgelu（`tile_op_strategy.cc` 的 unary 枚举无此项），不在本接线范围；其 ulp 语义与
α=1 swish 不同，将来若接入需单独评估。

---

<a id="spe_binary"></a>
## spe_binary（scalar / rvv）

Legacy public ABI reference. Current lowering uses [ext pointwise 2D](#pointwise-2d).

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_binary.cc
template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op, bool vector_scalar>
void spe_binary(MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
                MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
                MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
                int64_t lhs_size, int64_t rhs_size, int64_t out_size);
```

### ref

```cpp
for i in [0, out_size):
    lhs_val = lhs_ptr[i]; rhs_val = rhs_ptr[i]      // vector_scalar=false 时
    ADD: out_val = lhs+rhs; SUB: lhs-rhs; MUL: lhs*rhs; DIV: lhs/rhs
    out_ptr[i] = out_val

// vector_scalar=true 时（二元广播标量形式）：
for i in [0, out_size):
    lhs_val = lhs_size == 1 ? lhs_ptr[0] : lhs_ptr[i]
    rhs_val = rhs_size == 1 ? rhs_ptr[0] : rhs_ptr[i]
    out_ptr[i] = lhs_val op rhs_val
```

`op` 枚举：`ADD/SUB/MUL/DIV/MUL_ADD/POW/PReLU`。

#### 标量广播规则（size 三元组 + 模板尾参）

二元 elementwise 的任一操作数若为**广播标量**（full shape 元素数为 1，
即分配只给该操作数 1 个元素），必须发射 vector-scalar 内核：

- **标量侧 size 恒为 1**，不得用向量侧宽度充当标量侧 size；
- 模板尾参 `vector_scalar` 取 `true`（由 lowering 写入 attr
  `spe.vector_scalar`，codegen 读该 attr 选择注册的 `<true>` artifact 并渲染尾参）；
- rhs 标量 → `(vector_size, 1, vector_size)`；lhs 标量 → `(1, vector_size, vector_size)`
  （SUB/DIV 的 lhs 标量走内核的 fv/vf 形式；ADD/MUL 的 lhs 标量由内核**交换操作数后
  走 vf**（交换律），spe_binary.cc:299-308）；两侧都标量
  （1 元素输出）退化为 `(1, 1, 1)`，与 vv 形式语义等价（DIV 数值上差 ≤1 ulp：
  `<true>` 的 rhs 标量走 `1/x` 后乘，vv 走 `vfdiv.vv` 精确除）。

**为什么**：`<false>`（vv）内核按元素逐段读 rhs（RVV 汇编对 rhs 指针
`vle16.v`）。若把 1 元素（fp16 即 2 字节）缓冲交给 size=6 的 vv 调用，
内核会从该缓冲读 12 字节——**静默越界读堆内存**。mnv3s_f16 的 SE 尺度链
（`Add(x+3)`/`Div(/6)` 标量常量）曾因此把每 6 通道里 5 个尺度通道污染成
`clip(±inf)` 的 0/1，最终 softmax 输出虚假主类。

**fail-loud**：广播与否**只由轴映射结构判定**，不由 size 三元组推断。
`LinearPointwiseSuffix`（`src/paddle/cinn/hlir/spe/tile_access_lowering.cc`）
在向量后缀内逐轴看该操作数是否有映射轴：后缀里**没有任何映射轴**才是广播
（`broadcast = vector_begin < rank && !has_mapped_axis`），size 随即取 1；
既含映射轴又含未映射轴的后缀被判为非线性，该轴留在迭代循环里而**不**并入
向量段。缓冲安全另由**逐 tile 证明**兜底：`NormalizePointwiseSpan` 的
`required_guard`（storage 有效 ∧ storage 含**请求区间**，广播操作数的请求
区间收缩为单点）必须被 binder verifier 在冻结的 tile 网格上证明
（`VerifyPointwiseAccess` → `ProveBlockPredicate`，
`src/paddle/cinn/hlir/spe/tile_invocation_binding.cc`），证不出即编译期报错。
内核自身的 `SPE_ASSERT` 只检查三个 size 彼此相等，看不到缓冲实际大小，
拦不住本类缺陷。

**为什么这套规则对符号 extent 成立**：旧的静态断言「元素数 == 1 或
≥ vector_size」在 extent 变成符号量（分块窗口）后只能跳过，等于失效；轴映射
判定与 `required_guard` 证明都是结构性的，与 extent 是否常量无关。因此
`lhs_size` / `rhs_size` / `out_size` 允许是**逐 tile 表达式**（`x86` 侧表现为
共享的 `tile_scalar_*`），常量性不是契约的一部分；契约是「广播侧的值恰为字面
量 1」与「非广播侧与 out_size 是同一个表达式」。`test/spe/spe_eltwise_test.cc`
即按此断言。

**精度注意（fp16 DIV）**：RVV 的 `<true>` DIV 在 rhs 标量时先算
`rhs_val = 1/rhs_val` 再走 `vfmul.vf`（一次额外舍入，约 1 ulp）；lhs 标量
走 `vfrdiv.vf` 为精确除。hsigmoid 的 /6 属前者，误差 ~1 ulp（相对 ~5e-4），
远低于 f16 端到端容差，判定可接受；scalar（x86）实现为 double 精确除，
两侧数值测试按各自精度闭合。

### ir::Call

- Historical public 1D binary call assembly (12 reads; current lowering uses 13-read 2D):
  `read = [lhs, lhs_offset, lhs_bytes, rhs, rhs_offset, rhs_bytes, out, out_offset, out_bytes, lhs_size, rhs_size, out_size]`、
  `write = [out, out_offset]`，attr `{name_space=spekernel, dtype, semantic=op->name(),
  vector_scalar}`（仅二元写入；0 = 向量×向量，1 = 任一侧广播标量）。
- codegen 只查注册表选 `arch_space`/模板并渲染 `reads`（尾参取自
  `spe.vector_scalar`，缺省 0）：
  ```cpp
  // 向量 × 向量（三个 size 相等）
  spe_binary<T, T, T, spe_binary_op::ADD, false>(lhs, lhs_offset, sizeof(T), rhs, rhs_offset, sizeof(T),
                                                  out, out_offset, sizeof(T), size, size, size)
  // 向量 × 标量（rhs 广播标量；lhs 标量时为 (1, size, size)）
  spe_binary<T, T, T, spe_binary_op::ADD, true>(lhs, lhs_offset, sizeof(T), rhs, rhs_offset, sizeof(T),
                                                 out, out_offset, sizeof(T), size, 1, size)
  ```

---

<a id="spe_cast"></a>
## spe_cast（scalar / rvv）

Legacy public ABI reference. Current lowering uses [ext pointwise 2D](#pointwise-2d).

### 接口定义

```cpp
template <typename in_type, typename out_type>
void spe_cast(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),
              MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
              int64_t size);
```

RVV 注册了 `uint8_t/int32_t/int64_t/float/_spe_fp16_` 之间的实际转换组合；没有显式实例的类型组合回退到 scalar。

Current `pd_op.cast` uses `spe_cast_2d<I,O>` and the same complete-rectangle
normalizer as unary, with independent input/output byte row pitches. Dense
buffers remain one call; channel gaps fold as rows; non-unit inner strides
become a one-column rectangle. The constant bias Cast in `module_init` uses
the same path. Neither clamp-based address reconstruction nor a legacy 1D
stride interpretation is used. See [the current ABI](#pointwise-2d).

融合行为（组级）：cast 是 Identity parallel/temp-buffer 成员，向下游融合进 producer 的组（`gemm → cast`：
cast 在 GEMM 组内作为 elementwise 尾巴，一次调用覆盖结果）或与 consumer 同组（`cast → transpose`：头部的
cast 与 permute 同区域）。**mmt4d 输出直写 f32**（消除中间 f16 结果与末次舍入）需要 f32-out 的 mmt4d
asm 实例化（thirdparty RVV 实现是围绕 f16 asm blob 的显式特化），登记为后续项。

<a id="spe_reduce_max_cn"></a>
## spe_reduce_max_cn（第三方兼容实现，scalar / rvv）

### 接口定义

```cpp
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c, int64_t n, int64_t n_start, void *epilogue);
```

RVV 与 scalar 当前都只保留 `EPILOGUE_TYPE_NONE` 的 float/fp16 实例。

<a id="spe_reduce_avg_cn"></a>
## spe_reduce_avg_cn（第三方兼容实现）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_reduce_avg_cn.cc
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type,  in,  2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,         // 规约轴（spatial）
                       int64_t n,         // 通道数
                       int64_t n_start,   // 通道起始（当前恒 0）
                       void* epilogue);
```

### ref

```cpp
for ni in [0, n):
    out_val = 0
    for ci in [0, c):
        out_val += in[ci*in_stride[0] + ni*in_stride[1]]
    out_val /= c
    if epilogue_type == MINMAXCLIP:
        out_val = clamp(out_val, min_value, max_value)   // epilogue 为 null 时取类型极值
    out[ni*out_stride[0]] = out_val
```

- `in_stride[0]` = 全通道 spatial stride（字节），使相邻空间位置（相距 `full_c` 通道）沿规约轴相加，
  `n` 走通道轴；`in_stride[1] == sizeof(in_type)`、`out_stride[0] == sizeof(out_type)`。
- `epilogue == nullptr` 时取 `numeric_limits<out_type>` 极值（安全）。

第三方 `spekernel` 的同名归约保留原有方向、三个模板参数和 10 个读参数。
NHWC GlobalAveragePool 使用下面的扩展 `_nc` 实现。

<a id="spe_reduce_avg_nc-kernel-ext"></a>
## 扩展归约（spekernel_ext，scalar / rvv）

### 接口和布局

普通 `spe_reduce_{nc,cn}` 和量化 `spe_reduce_quantize_{nc,cn}` 均将操作类型收进
`mlir::speir::spekernel::spe_reduce_op` 模板参数（普通支持 `ReduceSum`/`ReduceMean`/`ReduceMin`/`ReduceMax`，
量化支持 `ReduceMean`/`ReduceSum`）：

```cpp
template <typename in_type, typename out_type, spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c, int64_t n);

template <typename in_type, typename out_type, spe_reduce_op op>
void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c, int64_t n,
                            float in_scale, int32_t in_zero_point,
                            float out_scale, int32_t out_zero_point);
```

两种方向都先传独立输出数 `c`，再传每个输出的归约长度 `n`。以第 `j` 个输出
和第 `i` 个归约元素为例，所有偏移和步长都以字节计。

| 后缀 | 输入 | 输入相对 `in + in_offset` 的字节偏移 | 典型场景 |
| --- | --- | --- | --- |
| `_nc` | `[n,c]` | `i*in_stride[0] + j*in_stride[1]` | NHWC 全局池化、SE、跨行归约 |
| `_cn` | `[c,n]` | `j*in_stride[0] + i*in_stride[1]` | NCHW 全局池化、连续尾轴归约 |

输出写到 `out + out_offset + j*out_stride[0]`。调用端已经把通道切片起点计入
输入和输出偏移。扩展归约不接收 start、epilogue 指针或 epilogue 模板参数。
需裁剪时保留独立的 Clip。窗口池化仍按自身的行表和 epilogue 契约执行。

普通四族的输入输出同型，均覆盖 FP16、FP32、FP64，以及 8、16、32、64 位的有符号和
无符号整数。量化 Avg 支持 INT8 输入和 INT8、FP16、FP32 输出，量化 Sum 支持 INT8
输入输出。量化归约对完整的整数和作零点修正，只有 Avg 除以 `n`。INT8 输出最后
执行一次重量化，浮点 Avg 输出直接存实域均值，忽略输出编码。内核类型覆盖范围与
ONNX 准入条件分别维护。

### ir::Call 和 EmitC

```text
reads  = [in, in_offset, {in_pitch, in_bytes},
          out, out_offset, {out_bytes, out_bytes}, c, n]
quantized_reads = reads + [in_scale, in_zero_point, out_scale, out_zero_point]
writes = [out, out_offset]
```

`LowerMean` 和 `MakePoolReduction` 显式传入 8 或 12 个读参数，并在写依赖中保留同一
输出张量和字节偏移。NHWC 全局池化的 `in_pitch` 是实际空间行距，`c` 是通道尾块
裁切后的有效元素数，`n=H*W`。SE 的 GAP 取全部 `C` 个通道，量化时向 FP16 临时向量
写入结果，输出编码传 `1.f, 0`。量化 Sum 有两种布局的 ABI 注册，当前图融合仅在
Default 使用。详见[量化归约](../okf-helper/references/nn.md#quantized-average-pooling-and-reduction)。

EmitC 按 `(spe.name_space, spe.func_name)` 选择注册项。扩展归约的模板由
`spe.dtype`、`spe.out_dtype`（缺省等于前者）和 `spe.semantic`（映射为 `spe_reduce_op`）
共同决定。扩展声明与第三方 `spe_reduce_{sum,avg,max}_{nc,cn}` 无同名冲突，统一登记在
`kKernelDecls`。变更前生成的扩展归约调用需重新编译。

---

<a id="spe_memcpy2d_quantize"></a>
## spe_memcpy2d_quantize（scalar / rvv）

保留的公共 requantization ABI，供旧调用者兼容使用。当前 `pd_op.requantize_linear`
发射 ext `spe_requantize_2d`，将显式 `DQ -> Q`（i8→f32→i8）合成一趟整数读写；
被观测为图输出的 f32 中间值不合并。下文保留旧接口及其算术依据，新接口沿用这些数值路径。

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memcpy2d_quantize.cc
template <typename in_type>
void spe_memcpy2d_quantize(void* in, int64_t in_offset, int64_t in_stride_0,
                           void* out, int64_t out_offset, int64_t out_stride_0,
                           float in_scale, int32_t in_zero_point,
                           float out_scale, int32_t out_zero_point,
                           int64_t n, int64_t c);
```

- **offset/stride 是元素单位**（`reinterpret_cast<in_type*>(in) + in_offset`、`input_ptr += in_stride_0`），
  与 `spe_memcpy2d<element_bytes>` 的字节单位不同——这是本文件第 3 条全局约定的唯一例外。
- 实例化只有 `int8_t` / `uint8_t`；in/out 同型，模板只有一个参数。
- `n` 行、每行 `c` 个元素；行跨步 `in_stride_0`/`out_stride_0` 是**元素**单位，`n == 1` 时只被
  循环自增用一次，属惰性参数。`in_stride_0 >= c` 是合法输入：内核按行跨步推进，所以一个
  `[rows, c]` 的二维区域可以一次搬完，不需要连续的 `rows*c` 元素。

### 算术契约（**按实现分别陈述**）

同一个 kernel 名在两条实现上的 f32 表达式不同，二者并不等价（差异在「减法/乘法的结合次序」）：

**① 标量实现**（无 RVV 的目标，即 x86 host 构建；init 与 forward 都走这条）——合并零点、先夹取再舍入：

```cpp
io_scale = in_scale / out_scale;                       // f32
io_zp    = out_zero_point - in_zero_point * io_scale;  // f32
v = static_cast<float>(x) * io_scale + io_zp;  clamp(v, -128, 127);  nearbyintf(v);
```

**② RVV 实现**（K3；init 阶段的 arch 是 `HostArch(arch_)`，它保留 rvv，所以 init 与 forward 都走这条）
有两条算术体：

- `n/4 != 0` 的主体：在 **fp16** 里 `vfmadd`（`merged_zp`/`scale_fp16`），精度约 2⁻¹¹ 相对误差。
- `n%4` 的尾部行（**`n ∈ {1,2,3}` 时只走这条**）：`vwsub.vx(x - in_zp)`（i16 精确）→ `vfwcvt.f.x.v` →
  `vfmul.vf(scale)` → `vfadd.vf(out_zp)` → `vfncvt.x.f.w` → `vnclip`（移位 0，不参与舍入）。
  即「先减 zp、再乘、再加」。

`vfncvt.x.f.w` / `nearbyintf` 都消费 **ambient `frm`/fenv**（本仓库不写它们，实际为 RNE），
契约按「依赖 ambient 舍入模式（当前 RNE）」陈述。

**算术体由 `n` 决定，不由 lowering 单方面决定**：`n >= 4` 会在设备侧落进 fp16 主体。
`numpy` 逐位复现（20000 组编码 × 全部 256 个 i8 取值，scale `2^U(-9,1)`、zp `U{-128..127}`）下，
f32 尾部与标量参考只差 15/5120000 个元素（max|Δ|=1），而 fp16 主体有 1.91% 元素偏差、max|Δ|=128
（含 656/20000 组编码的 fp16 溢出）；把 scale 收窄到 `2^U(-9,-6)` 后 fp16 主体仍有 2.11% 元素偏差。
`LowerRequantizeLinear` 因此只在**行跨步均匀**时把整块行折进 `n`：这是 requantize 边界在 section
视图上避免逐像素调用的唯一途径，算术体的选择按上表随 `n` 走。

### 数值差异（替换显式 DQ/Q 时的实测）

复现口径：旧组合 = `spe_dequantize`（整数精确减 zp，再 f32 乘 `in_scale`）+ 公共 `spe_quantize`
（f32 路径，`scale = 1.0/out_scale`）；编码分布 = 两个 scale 各自对数均匀 `2^U(-9,1)`、两个 zp 各自
`U{-128..127}`；每个编码跑全部 256 个 i8 取值。20000 组编码下的差异组数：

| 对比 | 差异组数 |
| --- | --- |
| 标量合并式 vs RVV 尾部行 | 9 |
| 标量合并式 vs 旧 `DQ∘Q` 组合 | 9 |
| RVV 尾部行 vs 旧 `DQ∘Q` 组合 | 2 |

即在**小 scale（≪1）**下设备侧几乎就是被替换的旧组合（只差 `out_scale` 用除法还是倒数），x86/标量
那条与两者都略有偏差；scale 量级接近 1 时排序会反转。现有 fixture 的编码
（pool 的 `0.125/-11 → 0.09375/6`、binary-mul 的 `0.125/0 → 0.015625/0`）在三条表达式下对全部
256 个 i8 逐位一致。

### ir::Call

Current `LowerRequantizeLinear` emits `spe_requantize_2d<I,O>` in the ext
namespace, using byte offsets/pitches and geometry before encodings. See
[the current 2D ABI](#pointwise-2d). The legacy public signature above remains
an arithmetic and compatibility reference; old function pointers cannot bind
the new template. `FoldPointwiseRows` preserves n/c, and full-region proof
uses `PointwiseCoveredBlock` instead of the first-row anchor.

---

<a id="spe_memcpy"></a>
## spe_memcpy（scalar / rvv）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memory.cc
void spe_memcpy(void* dst, const void* src, int64_t size);   // size 单位字节
```

### ref

```cpp
memcpy(dst, src, size)
```

### ir::Call

- lowering（weight 暂存 / init copy）：显式装配全部 3 个 runtime 参数：
  `read = [dst, src /*或 src+off*/, size_bytes]`、`write = [dst]`，
  attr `{name_space=spekernel, dtype}`。dst 同时出现在 reads（ABI 第 1 参）与 writes
  （副作用集合）。
- codegen 只查注册表选 `arch_space` 并渲染 `reads`：
  ```cpp
  spe_memcpy(weight_tmp, weight, kh*kw*cin*elem_bytes)
  ```

---

## epilogue 位掩码（`spe_kernel_op_types.h`）

| 常量 | 值 | 含义 |
|---|---|---|
| `EPILOGUE_TYPE_NONE` | 1 | 纯 C=A·B |
| `EPILOGUE_TYPE_MINMAXCLIP` | 128（`1<<7`） | clip 到 [min,max]（relu = [0,+inf]） |
| `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | 136（`1<<3\|1<<7`） | bias + clip（clip 无界时等价纯 bias） |
| `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | 140（`1<<2\|1<<3\|1<<7`） | int8 requant |
| `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | 138（`1<<1\|1<<3\|1<<7`） | int8 dequant |

`spe_epilogue_params_t<float>` 字段：`AddBias{ bias, bias_stride_0 }`、`MinMaxClip{ f_min_value,
f_max_value, min_value, max_value }`、`MulScalar`、`LeakyRelu`、`PReLU` 等，按 epilogue 掩码选择性填充。
**不加独立的 `EPILOGUE_TYPE_ADD_BIAS` 定义/实例**：纯 bias 由 `ADD_BIAS_MINMAXCLIP` + 无界 clip 区间
表达（lowering 在无 clip 时把 `f_min_value/f_max_value` 显式写成类型边界——fp16 输出 ±65504，
fp32 ±FLT_MAX；epilogue 结构体固定 `spe_epilogue_params_t<float>`，kernel 侧统一按 float 解读）。

## scalar 显式实例化矩阵（对拍必须落在这些组合，否则 link 失败）

| dtype | mmt4d block（scalar 已实例化） |
|---|---|
| fp32 | `{16,32,8}` + `ADD_BIAS_MINMAXCLIP(136)`；transb `{8,32,8}` + `ADD_BIAS_MINMAXCLIP(136)` |
| fp16 | `{16,32,8}` + `ADD_BIAS_MINMAXCLIP(136)`、`ADD_BIAS_MINMAXCLIP_INPLACE_ADD` 等 |
| int8 | `{8,16,8}` requant(140)/dequant(138)/none(1)、`{8,8,8}`（`spe_mmt4d_quantize.cc`） |

> phase-1 x86 模拟器报 vlen=1024 → `DecideInnerTile` 产出 `{16,32,8}`，与上表对齐。
> 历史遗留：scalar 只实例化 `{16,32,8}` 而没有 vlen256 的 `{8,16,8}`，导致首版 e2e 报
> `undefined symbol: spe_mmt4d<...,spe_kernel_block_m8n16k8,...>`。修法是把 block 决策对齐到
> scalar 实例（`{16,32,8}`）+ 补 `ADD_BIAS` 实例。

## codegen 铁律与坑（实测踩过）

1. **`spe_pack` 无条件读 `pad_raw[0]`** → 传 `nullptr` 会 SIGSEGV。lowering 用
   `MakeSpePadZero()` 占位，渲染为 `&kSpinePackPadZero`。
2. **`spe_mmt4d` 末参是结构体指针不是裸 bias 指针** → 裸指针会被当结构体解引用 `bias_stride_0`
   而非法访问。epilogue 由 lowering 以不可变链（`MakeSpeEpilogue` + `MakeSpeEpilogueUpdate`）
   装配，codegen 按链结构渲染 `spe_epilogue_params_t<float>` 声明与逐字段赋值。
3. **输入 buffer 非 const 声明**：scalar kernel 的 memref 指针是 `void*`，kernel-ext 是 `const T*`；
   non-const 源能同时转换，const 源不行。
4. **输入 arg 绑定用 `arg.name().substr(1)`** + slot 越界防护（emitc 侧的 `%` 前缀约定）。
5. **生成源必须 `using namespace mlir::speir::spekernel`**，否则 `spe_mmt4d` 等非限定名找不到。
6. **临时 buffer 命名按 source op 地址后缀**（`TempName`），避免同 region 两个 conv 的
   `temp_im2col`/`dw_weight_tmp` 撞名。
7. **group-local scratch 用 tile-local offset 0 寻址**；persistent/全局张量用全局 tile-origin 偏移。

## 偏移语义

- group 中间 buffer 是 group 自己管理的：`kGroupLocalScratch` 按 tile extent 精确分配，
  kernel 用 tile-local offset 0。
- persistent / 全局张量用全局 tile-origin 偏移（`global_offset * elem_bytes`，global 偏移用
  `full_shape` 行主序 stride 计算）。
- 落地：`TileLoweringContext` 带 `full_shape`（until 全量输出形状）和 `tile_local_tensors`
  （`view.storage==kGroupLocalScratch` 的集合）；conv 的 M 索引算术用 `full_shape`，写 scratch
  输出用 tile-local `oh_local = oh - origin[h]`；elementwise 的 per-tensor 偏移按集合判 0 或 global。

## 遗留缺口（截至 2026-08-21，e2e N=1 未暴露）

- `spe_im2col_2d` 对 `N>1`：input 基址未按 batch `n` 偏移。

## Residency 契约与 prepare 候选（group_prepare 段，已落地）

### 三层驻留（`Residency`，`tile_tensor_view.h`）

worker 的 TCM 按生命周期分三层，每层归决策栈的不同层所有：

| 层 | 生命期 | 写者 | 寻址 |
|---|---|---|---|
| `kDdr` | 组边界张量（全局 DDR） | 按数据依赖完成的生产者 | origin 0；logical point 减 origin 后乘实际 stride |
| `kTcmPrepared` | per-worker 常量（A 级集合） | **group_prepare 段**（tile 循环前，每 worker 一次） | origin 0、独立 prepared layout |
| `kTcmScratch` | per-tile 数据（macro-step scratch + 组内中间量） | tile body 内的 kernel call | producer origin 为 materialized begin；kernel scratch 保持自身局部布局 |

`Residency` 仅描述存储位置与生命期；所有驻留形式均通过 `TileStorageView.origin`
和 `strides_elements` 映射逻辑坐标，不能由驻留标签推导可读域或输出迭代域。
loop schedule 的作用域止于 tile body；prepare 段由 BucketLower 分层摆放
（详见 `loop_schedule.md` §7.1）。

### Computed worker preparation

Initializer staging and computed preparation share the placement before
`tile_inner`, but have different semantics. `worker_prepare` is an explicit
lowering destination for invocation-local computations whose operands are all
available at worker entry. Floating SE uses it for attention. Integer SE additionally prepares gate
Quantize after its FP16 interior, retaining INT8 feature and output boundaries. These persistent tensors are internal
scratch, separate from prepared initializer operand bindings.
`worker_batches` describes the contiguous leading-axis interval covered by that
worker. The driver guards preparation against idle workers.

`SpmdTempBufferInterface::GetWorkerPreparation` describes resident buffers and
workspace separately. Resident buffers remain live through every inner iteration;
workspace is confined to preparation and can share space with subsequent compute.
Neither is an initializer-staging candidate, and constant capacity calibration
must not remove their bytes. Preparation kernel calls retain tensor references
inside offset pointer expressions in both read_args and write_args.

### A 级集合 = prepare 候选（同一 interface 定义）

**prepare 候选 = `SpmdTempBufferInterface::GetPrepareCandidates` 报出的 operand**——即
`DescribeTileAccess` 的整读包络覆盖完整逻辑域的常量 operand（经唯一 `PropagateInputTiles`
预算 adapter 投影，属性/缺省 slot 不计存储），当前集合 =
conv 族的 packed weight + bias。A 级的**预算侧**（`GetBudget` 的 `constant_buffer_size`）与
**执行侧**（prepare 段 staging 什么）定义在同一 interface，天然同源、不会漂移：

- **prepare 开关** = declarer 的 whole-weight 容量规则（`weight_full_fits`，比的是 staged
  常量集合（weight+bias+整读标量，`GetPrepareCandidates` 之和）+ 最小 feature 驻留 ≤ TCM），
  经 `framework::DerivePreparePlan` 单一出处求值——搜索侧与执行侧同判，非 per-op 名单。
  开关打开时该 op 的 A 级 operand 全部进 prepare 段（weight + bias）；dwconv 的容量规则
  比较的就是 staged 常量集本身（DIRECT 原地读 feature，无 min-feature 项），且其 prepared
  bias **不补零**（kernel 只读本块 cin 个 bias，与 mmt4d 家族的 nb 宽读不同）。超容 conv 与
  matmul 不 prepare——**A 级为 0**（非 prepared 的 op 在 group_prepare 段什么都不搬），
  weight 块驻留完全由 declarer 的 level-B footprint（`mmt4d_weight_tcm` / `dc_weight_tcm` /
  `dw_weight_tmp`）按 buffer 计价。
- **per-step staging 的寻址规则（与 kernel 自身寻址同构，缺一不可）**：
  1. 源块 = **全局逻辑块** `n_start / nb`（`n_start` = `MakeOutputAxisBlock` 给出的
     output C 逻辑起点）——用物理 scratch C 或窗口本地 `ocb` 会让被切到
     非零原点 strip 的组搬错权重切片；
  2. 跨度 = 该步 kernel 实际读的块数 `ceil(n_count / nb)`，**不是** 整个 `n_tile` ——
     尾步的 n 被夹到剩余列数，多拷的块 kernel 永远不读，却会越过 packed 常量的末端
     （resnet50 f16 t1 的 512→1024 1x1：32 块的 buffer 按 3×11 块步进拷，尾步多读
     32768 字节；数值无感、ASAN 必炸）。direct conv 的整权驻留 kernel 偏移用同一
     `n_start/nb` 折叠；im2col 的整权 rhs 使用同一 global logical block。
- **ABI 不变**：prepared weight 就是把原本 tile body 里的 staging memcpy 挪到 prepare 段
  （dst 按 source op + 原始 operand slot 直接绑定 invocation）；prepared bias 是把
  epilogue 链 `AddBias.bias` 的值从 DDR operand 换成 TCM 缓冲 tensor（codegen 按引用渲染成
  `shared_buffer + offset` 局部指针，纯地址切换）。

## Direct 卷积的物理读取保护

IME2 direct-conv 内核即使只有一个 W block 的有效输出，也可能加载两个
packed W block。对于已知单 W 步、无输出 W halo、有效感受野不超过一个
block 的窗口，编译器可使用单 block 行步长，但必须分配额外一个可读行。
`pack_guard_rows` 属于共享调度声明：feature pack 显式写入该行，scratch
容量包含该行，compute 的逻辑输出高度不变。无效 M lane 可读取后续行，
最后一次读取落在 guard 内；只截断到逻辑感受野大小不符合物理读取契约。

## Plain window AveragePool epilogue

`LowerPool2dAvg` emits `spe_pool2d_avg_nc` with
`spe.epilogue_type = EPILOGUE_TYPE_NONE`: ONNX AveragePool has no implicit
activation and must preserve negative averages. `count_include_pad` remains
the twelfth runtime read argument; row-table validity controls the divisor.
Each registered geometry provides a `NONE` instance. Legacy `MINMAXCLIP`
means ordered ReLU only, with no runtime bounds. It preserves NaN and negative
zero and cannot express a finite upper bound. A bounded Clip stays explicit.
Quantized ReLU uses real zero before the output zero point is added.
Runtime argument order, element-unit strides, and row-table ownership are unchanged.


## Canonical window-input migration

All NN lowerers receive only `OpTileInvocation` and `TileLoweringContext`.
The invocation supplies geometry and bound storage; the context retains frozen
schedule, budget, and preparation-lifetime decisions.
Feature operand slot 0 and access 0 come from `RequireTensorOperand` and
`RequireOperandAccess`; output result 0 comes from `RequireOutput`. Each input
request is derived from a block built with `MakeOutputAxisBlock` over that
result's absolute logical `iteration_region`. The input base, N/C mapping,
physical strides, and semantic H/W bounds come exclusively from the operand's
`TileStorageView`, `OperandAccess`, and `NormalizeWindow2D`.

The binder proves the entire access demand over the output iteration region is
available. `VerifyBlockAccess` checks that certificate before normalized input
arguments are consumed. A symbolic block guard is justified only by bounded
block construction and the registered monotone mapping; a statically false
guard is rejected. Storage capacity alone never proves availability. Missing
in-domain input data must not become a null row or padding value.

The adapters retain the existing kernel signatures and frozen schedule facts:

- Im2col uses `o_start={0,0}`, `pad={valid_h_begin,valid_w_begin}`, the first
  valid input base, and `{readable_h,readable_w}`. Its existing local stride/tap
  calculation then addresses the same requested logical taps. Image strides
  remain element counts; the scalar and RVV bounds checks handle full padding.
  The following pack reads only the initialized `output_count` im2col rows;
  unused packed capacity is filled through the existing pad path.
- Direct pack uses the same base/readable size, `o_start={start_h,start_w}`, and
  zero runtime padding. Packed macro dimensions and guard rows are unchanged.
  Lanes beyond the actual semantic request are filled by the existing pack
  boundary path; they do not create an extra demand for another worker's data.
- DWConv and average/max pool use the existing row-table builder over the raw
  input tensor, normalized element offset, and physical element strides. This
  avoids nested pointer arithmetic. A null row and the W mask describe only
  semantic padding, preserving average include/exclude-pad and max seed rules.
- The 1x1 direct-input `spe_pack` path has no leading-pad coordinate. Both its
  row-wise and materialized forms therefore pack and compute only the valid
  span, with the output beginning advanced by the same normalized displacement.
  Advancing the output pointer while keeping the original count would overrun a
  leading halo window. Materialized multirow spans require a physically
  contiguous mapped rectangle. Empty spans use a real backing tensor and offset
  zero because public `spe_pack` forms its byte base even for M=0; its pad buffer
  remains nonnull. Compute has M=0 and a safe output offset in that case.

The canonical regions keep element units until a public memref adapter converts
an offset or stride to bytes. No bound-view byte offset is added a second time.
Output addresses use `TileOutput.storage.ElemOffset` / `ByteOffset` on absolute
points from that result's iteration region. NN lowering has no legacy core
origin or halo-coordinate adapter. Physical strides come from each bound view,
including output sections with a larger containing tensor's channel pitch.

Original operand slots select parameters even when preceding slots are absent.
`VerifyOperandAccess` validates the binder's certificate before a parameter or
non-window feature is consumed. Prepared weights/bias/scales replace the
corresponding invocation slot with their actual storage view and
`kTcmPrepared` residency; NN lowering performs no second lookup by tensor name.
Parameter pointers and scalar loads use the parameter's own logical origin and
storage offset. Existing local staging, padded capacities, epilogue contracts,
kernel selection, macro sizes, and scratch budgets remain unchanged.

The remaining NN families use the same separation:

- Global average/max reduction maps N/C from the output block and takes the
  full H/W reduction domain from its access descriptor. Layout-only stride
  checks are separate from the binder's availability proof, so a valid N/C
  strip does not need to contain unrelated batches or channels.
- Matmul packs the active logical M interval at the lhs view's independently
  mapped byte offset and reads full K. Packed RHS dimensions come from its own
  logical domain. The frozen single-M-block limit and packed read schedule are
  retained; output N selects the global weight and epilogue block.
- Softmax and LogSoftmax share worker-bounded NC/CN iteration and the public
  workspace sizing contract. Each worker owns complete reduction distributions;
  independent storage maps supply input/output offsets and byte pitches.
  Capacity shapes do not define reduction geometry.
- SE slot 0 has distinct GAP and gate accesses. GAP access 0 reads the full
  boundary input across the independently validated worker batch range; gate
  access `num_operands` maps the semantic output region pointwise. The worker
  preparation, attention lifetime, FC calls, and quantization sequence remain
  unchanged.
- Resize retains full-input rational sampling and the existing NHWC kernel
  ABI. Its input/output pointers and H/W strides are element counts, while
  full sizes and output starts remain logical coordinates. Output iteration is
  intersected with its logical domain before sampling.

Direct-convolution compact-row eligibility retains the frozen no-W-halo
schedule gate: scratch capacity W equals the recorded nominal W only when its
nonnegative propagated W halo is zero. DDR eligibility is unchanged. This
schedule constraint does not participate in semantic input-window derivation.
All family entry points and the driver now consume explicit storage/invocation
bindings. The legacy `TileTensor` APIs and coordinate adapters have been removed.
Coverage proofs must reject unknown block predicates, and tagged ordinal ranges
must match the actual dominating For before optimization.

Storage tests cover an independent stride/dilation tap oracle, leading-halo
pointwise output bounds, full-padding empty spans, and nonzero batch/channel
origins. Kernel and emitted-code regressions still verify the complete ABI and
schedule integration; helper tests alone do not certify a binder.

Convolution scheduling receives active iteration extents and static nominal
capacity as separate arguments. DDR output capacity for the schedule comes from
its frozen operation tile plan; scratch capacity comes from the materialized
storage view. The same explicit nominal argument is supplied by search and
prepare analysis. Clipped expressions such as
`Max(0, Min(origin + size, full) - Max(origin, 0))` only determine active counts;
no NN lowerer or convolution declarer uses `NominalTileExtentOf` to recover
capacity from their syntax. Existing constantness-based macro limits still use
active extents, and search-side halo projection is applied exactly once.

### DepthToSpace using the existing memcpy2d ABI

DepthToSpace reuses `spekernel::spe_memcpy2d<element_bytes>` with eight explicit
read arguments: input base, input byte offset, input byte row pitch, output
base, output byte offset, output byte row pitch, row count, column count.
It uses `rows=W`, `columns=1`, input pitch `input_stride_w*sizeof(T)` and output
pitch `blocksize*output_stride_w*sizeof(T)`. Rows/columns are element counts,
while offsets/pitches are bytes. The dtype attribute selects the existing
registered template width; it is not an extra runtime argument. EmitC renders
the existing ABI registry entry and does not reconstruct layout or dimensions.

### Constant MatMul macro-call replay

Constant MatMul may pack multiple M microblocks and invoke MMT4D with an
active M/N extent larger than mb/nb. Packed A is `[Mstep/mb,kc,mb,kb]`.
An explicitly selected RHS staging schedule uses
`[Nstep/nb,kc,nb,kb]`; its copy starts at the global packed N-block offset
and spans only the active N-block ceiling. Copy pointer arithmetic is in
elements, while memref offsets, strides and copy sizes remain bytes.
The staged compute uses RHS offset zero, retaining the original global
`m_start`/`n_start` for epilogues and the output's actual row pitch.
The existing scalar/IME2 kernel already iterates over these microblocks;
no kernel signature or CodeGen-side geometry inference is added.

## Standalone normalization primitives and runtime matrix bias

`pd_op.erf` and `pd_op.sqrt` use the existing typed `spe_unary_2d`
artifacts; `pd_op.pow` uses `spe_binary_2d(POW)` with ordered operands and
ordinary broadcast strides. Their explicit temporary-buffer declarations are
zero: these kernels do not allocate compiler-owned scratch.

`pd_op.mean` and `pd_op.sum` own their complete reduction domain on each worker. Contiguous
reduction axes are collapsed only after proving the corresponding physical
strides. Both ops use the [extension reduction ABI](#spe_reduce_avg_nc-kernel-ext).
A contiguous trailing span uses `spe_reduce_cn<T, T, op>` (`ReduceMean`/`ReduceSum`) with one output per
call. Other spans use `spe_reduce_nc<T, T, op>` with a contiguous mapped output
vector when possible, or one output per call for strided views. The selector
uses target capabilities to choose the scalar or RVV artifact. A section
whose reduction axes cannot be collapsed requires bufferization to materialize
a compatible view.

For FP16 and FP32 Sum/Mean, the extension preserves NaN and signed infinities
without implicit clipping. RVV accumulates in FP32 and narrows FP16 once.
Extreme finite FP32 sums can overflow on RVV even when the scalar double
accumulator remains finite. Third-party kernels retain their dtype-bound
clipping behavior.

Runtime `matmul_mmt4d` retains a float AddBias container. Its optional bias is
a logical `[N]` vector normalized to FP32 before specialization. The access
contract provides full bias backing, including when the current output tile
starts at a nonzero column. Tail staging copies the full logical vector;
`n_start` and the `nb * sizeof(float)` byte stride select the global bias block.
The packed RHS is different: it is tile-local, with static `rhs_nc` supplied by
the same nominal-capacity declaration that budgets it. Active tails control
pack reads, and tile-local `ni` selects packed blocks. Full logical N must not
be reused as packed RHS capacity.

### Stable LogSigmoid primitives

Provider normalization can emit `pd_op.neg` and `pd_op.softplus` for an
unobservable `Log(Sigmoid(x))` chain. Both map to the existing `spe_unary_2d`
ABI and existing `spe_unary_op` values. Neg selects scalar/RVV FP32/FP16
artifacts; Softplus selects scalar FP32/FP16 artifacts. Softplus uses the
stable `max(x,0) + log1p(exp(-abs(x)))` formula and accepts only ONNX default
semantics. No new configuration payload, scratch space, or ABI is introduced.

## Native Gather stripe ABI

`mlir::speir::spekernel_ext::{scalar,rvv}::spe_gather<element_bytes, Index>` takes exactly
nine arguments: `data, indices, output, axis_extent, axis_stride, data_step,
index_step, output_step, count`. Element widths are 1/2/4/8 and Index is int32_t
or int64_t. `SelectSpeGatherNs` validates these eight instantiated combinations
and selects the RVV artifact only when both the requested architecture supports
RVV and the target package advertises RVV capability;
otherwise it selects the portable scalar artifact. Cross-EPC selection follows
target capabilities rather than the host library ISA. Both namespaces share the
same stripe ABI. See [kernel implementation](../okf-helper/references/gather.md)
for copy semantics. Lowering coalesces a retained suffix only when the clipped
worker region and bound strides prove continuity in both source and destination,
and index coordinates stay invariant. Unit-stride invariant-index calls copy
all `count` elements in one checked chunk. RVV calls `spe_memcpy` inside the
chunk loop; signed/noncontiguous and varying-index calls retain element chunks.

For lane t, copy one element from `data[t*data_step + normalize(indices[t*index_step])*axis_stride]`
to `output[t*output_step]`. Every stride is in elements of its pointer's type;
view offsets have already been applied. Negative indices normalize only after
checking `[-axis_extent,axis_extent)`; invalid geometry/indices fail explicitly.
Count zero dereferences nothing. Caller proofs cover reachable allocation spans,
intermediate offset overflow and disjoint writes, including signed strides.

Lowering supplies actual worker live regions and all nine read_args. write_args
identify the output tensor and offset; attributes explicitly identify namespace,
element width and index dtype. Kernel ABI/prologue registration controls symbol
selection and declaration; EmitC infers no axis, shape, stride or worker partition.
The kernel has no allocation or internal worker split.
