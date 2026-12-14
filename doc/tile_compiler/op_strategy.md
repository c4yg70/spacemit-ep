# Tile Compiler Op 策略（逐 pd_op 说明）

The ordinary QDQ operand schema and pre-grouping int8 preparation contract are
specified in [QDQ through Stage-2](qdq_representation.md). The SE and elementwise sections
also describe integer-boundary execution and explicit Quantize/Dequantize lowering.


> **统一 SPE IR：** 所有 kernel lowering 都显式提供完整有序 `reads`、副作用
> `writes` 及 `spe.name_space`/`spe.func_name` 属性。数组是 `MakeSpeArray` 的
> 一等 IR 值，epilogue 是不可变的构造/更新链；driver 从这些表达式收集 loop
> 依赖并负责放置，EmitC 仅做架构 namespace、模板选择和有序参数渲染。

> 本文档逐 `pd_op` 描述其在 SPE（tile-compiler）上的 lower 方式：每个 op 一节，
> 给出 **profile**（形状/语义变换）与 **strategy**（loop 结构 + spine-kernel 调用伪代码）。
>
> 权威依据（落代码前回读源码核对行号，禁止凭印象）：
> - PIR op → TileOp 分派：`src/paddle/cinn/hlir/spe/tile_op_strategy.cc`（`LowerOpMulti` / `LowerOp`）
> - 各族执行 lowering：`src/paddle/cinn/hlir/spe/nn.cc`、`eltwise.cc`、`transform.cc`
> - kernel ABI 与发射形态：见同目录 `spe_kernel.md`

Whole operator 的独立注册、分组、memref ABI 和 JIT 打包见
[operator_call.md](operator_call.md)。不带 mask 的三输入 `pd_op.attention` 和 `pd_op.yolo_decode` 走该路径，不进入下述 tile kernel 分派。

## Standalone normalization primitives

Capability claims for `Erf`, `Sqrt`, `Log`, `Sin`, `Cos`, `Neg`, `Softplus`, `Pow`, `ReduceMean`, and `ReduceSum` do not depend on
frontend fusion succeeding. They require static positive dimensions, matching
FP16/FP32 feature and output types, and output ranks one through four (the
current input axis-role contract). Scalar Pow
operands use the existing unit-element backing and ordinary broadcast rules.
`Erf`/`Sqrt`/`Log`/`Sin`/`Cos`/`Neg`/`Softplus` use `spe_unary_2d`; ordered `Pow(base, exponent)` uses
`spe_binary_2d` with the public `POW` artifact. Integer exponents and incompatible
broadcast/output shapes are rejected by the backend check after ORT graph import.

Before backend optimization ownership is selected, the provider normalizes an
unobservable single-consumer `Log(Sigmoid(x))` to `Neg -> Softplus -> Neg`.
The shared rule preserves the final output and admits only standard-domain,
attribute-free nodes with identical static FP16/FP32 shapes and types.
`pd_op.neg` and `pd_op.softplus` reuse the ordinary unary access, zero-scratch,
and 2D ABI path. Softplus accepts only ONNX defaults (beta 1 and threshold 20
when those PIR attributes are present); parameterized variants are rejected.
Its scalar artifact computes `max(x,0) + log1p(exp(-abs(x)))`; Neg can select
scalar or RVV. No new kernel ABI is required.

TileCompiler's `ResolveReduceMean` adapter retains its positive-static rank<=4,
consecutive-axis and non-scalar-output admission for both `ReduceMean` and `ReduceSum`
(enforcing the ONNX input-axes opset floor: opset >= 13 for `ReduceSum`, opset >= 18 for `ReduceMean`). Its existing graph transformer
may supply folded axes metadata. Shared import uses `ResolveReduction` for
Mean/Max/Sum semantics and reads actual immutable initializer bytes directly;
Default never enables SpineGraphTransformer. Canonical PIR has `axis` and
Boolean `keepdim`. Concrete and symbolic inference also accept the generic
builder's rank-one integer `pd_op.assign_value` axis operand. Missing/empty axes reduce
all dimensions unless `noop_with_empty_axes=1`, which imports `pd_op.copy`.
Shared inference preserves logical rank-zero results without backend-specific
shape rules. Default additionally executes nonconsecutive axes and known-rank
dynamic extents; these do not expand TileCompiler admission.

`pd_op.mean` and `pd_op.sum` map to the existing `reduce_mean` / `reduce_sum` access interfaces. Reduction
input axes remain full reads; independent axes map to output tiles, including
rank changes when dimensions are dropped. `LowerMean` in `eltwise.cc` proves
physical continuity of the full reduction span before flattening it into one
kernel reduction. `AcceptsSectionStorage` applies the same condition before
Split/Concat section aliases are committed; rejected pitched reduction spans
use the existing bufferization copy materialization. Contiguous trailing
reductions select `spekernel_ext::spe_reduce_cn<T,T,op>` (`ReduceMean`/`ReduceSum`) over `[c,n]`.
Other reductions select `spe_reduce_nc<T,T,op>` over `[n,c]`, batching a
physically contiguous mapped output last axis or looping over single elements
for strided views. Both layouts pass the output count `c` followed by the
reduction length `n`. Input/output byte offsets and pitches come from bound storage
views. Multiple reduced axes use one accumulation, with no intermediate FP16
rounding. No scratch allocation is required.

## Static Squeeze and Unsqueeze views

`Squeeze` and `Unsqueeze` enter TileCompiler only after static capability
validation. Data and result types must match an importer-supported dtype;
logical ranks must be at most four, extents must be positive, and the storage
byte count must fit `int64`. The declared output must exactly match ONNX axis
semantics. Negative axes are normalized against input rank for Squeeze and
output rank for Unsqueeze; duplicate, out-of-range, or non-singleton Squeeze
axes are rejected. Missing or empty Squeeze axes remove every singleton;
Unsqueeze requires an axes attribute.

For input-based axes, `FoldShapeOpConstantAttrs` must have produced an INTS
attribute from a constant, one-dimensional INT64 initializer with matching
length. A scalar INT64 initializer cannot supply the required axis vector.
Runtime or unresolved axes are rejected by the TileCompiler check after ORT
graph import. The importer removes the folded axes operand and emits the
canonical `axis` attribute. `ResolveShapeView` checks static geometry for
TileCompiler. Shared import also accepts symbolic extents and validates axes
with generic inference. Both backends retain native Squeeze/Unsqueeze and
their axis-role propagation for BOOL and other supported types, including
scalar endpoints. Bufferization and `LowerFlatten` handle physical storage.

## Native constant Gather import

ONNX Gather imports as one registered `pd_op.gather`, retaining the original
data and index operands and a normalized static integer `axis`. Import does not
emit Slice/Squeeze/Concat or an output Reshape. After attention matching, frontend
optimization converts proven initializer indices with `index_is_scalar:true` into
a same-rank unit Slice followed by a Reshape removing the selected axis; genuine
unit vectors and ND indices remain native. See [scalar canonicalization](frontend_canonicalization.md#native-gather-logical-rank). The schema is `(Tensor x, Tensor index, int64_t axis=0,
bool index_is_scalar=false)`. The generic builder also emits exactly two tensor
operands and uses attributes for axis and scalar metadata.

Imported scalar indices have rank zero and `index_is_scalar=true`. The
marker also distinguishes a legacy scalar carrier from a true unit vector. True requires rank-zero or `[1]` index storage and
suppresses index dimensions in the output shape. False or absent preserves all
index dimensions; a naturally rank-zero index already has no dimensions to
insert. An index tensor with shape `[1]` or `[1,1]` is never inferred to be scalar
from its element count. The result is always
`data[:axis] + logical_index_shape + data[axis+1:]`, with the data dtype.
The generic builder delegates to static InferMeta; static and symbolic inference
share explicit scalar-marker and axis validation. Malformed markers and invalid
scalar backing geometry fail rather than select a legacy interpretation.

Constant INT32/INT64 indices and positive static data/index geometry remain the
ONNX admission contract. Import requires actual initializer membership, a checked
product of all index dimensions, exact payload bytes and every index in
`[-axis_extent, axis_extent)`. Scalar count is one. Negative values, repeated
indices and the original initializer SSA/payload are preserved. Shared constants
are not rewritten. Runtime indices, zero extents and scalar results remain
outside ONNX admission. `ResolveGather` also checks matching dtype, checked byte
sizes, axis range and the exact declared ONNX output shape.

Remaining native Gather lowers through `SelectSpeGatherNs` to the scalar or RVV
`spekernel_ext::spe_gather` stripe kernel with the same ABI. The selected source axis is a full boundary read; retained source
axes and logical index axes map explicitly into output coordinates. The existing
SPMD scheduler may partition any independent output axis, including a scalar-index
Gather with a large output. Lowering uses bound view origins/element strides,
serial outer coordinates and one final-axis stripe, with no dense-layout assumption
or second worker split. Logical scalar indices remove their axis; genuine `[1]`
indices retain it. Negative indices are normalized with kernel range checks.
The older three-operand pd-to-CINN pattern does not consume this native schema.
See [kernel ABI](spe_kernel.md#native-gather-stripe-abi) for the explicit call.

Each worker's Gather lowering merges only a proven contiguous retained suffix
of its clipped output region. Invariant-index, unit-stride kernel calls copy the
whole stripe after one index check; other calls preserve per-element semantics.
The thread grid and nine-argument kernel ABI are unchanged.

## Operand-slot invocation contract

`OpTileInvocation` preserves every original PIR operand slot as `kTensor`,
`kAttribute`, or `kAbsent`, and every result in result order. Each tensor slot
owns its access descriptors, identified by `access_id`; two slots referencing
one SSA value remain two independent uses. Attribute values are read from the
operation or their existing defining constants. `RequireTensorOperand`,
`RequireOperandAccess`, and `RequireOutput` reject missing or misaligned slots.

`SpineLoweredOp::operand_argument_indices` maps original slots to the runtime
input segment with optional indices. `CompatibleInfo::RealOperandIndices`
reuses the registered mapper's ABI ordering. `RuntimeOperandIndices` excludes
absent operands and `pd_op.full` metadata. Collection and
prepare lookup use these slots, so a constant clip operand does not shift a
later pad operand, and a repeated SSA value cannot overwrite another use.

`CompatibleInfo::IsMetadataOnlyOp` is the shared classification for those
attribute carriers. Group collection and bufferization exclude them before
building executable operation lists or allocating results. Bufferization's
ordered `init_ops()` list also owns init lifetime epochs and supplies `LowerInit`.
Literal view parameters have already been folded into attributes at this point.
Each `pd_op.assign_value` used as a tensor owns storage in `module_init` and
follows the same positive-extent requirement as other tensors. A single value
uses `spe_fill_n` and an explicit list uses `spe_memcpy`.

`MakeOpTileInvocation` only assembles already-bound views and validates slot,
rank, dtype and descriptor identities. It does not infer a storage origin or
prove symbolic coverage. An unmigrated access family keeps an explicit legacy
reason and empty descriptors; it never receives a synthetic identity mapping.
The binder must prove `TileStorageView::Validate` and each access's complete
semantic-valid read region against the bound availability before dispatch.

Every family now receives `LowerX(invocation, ctx)` through the single
`LowerOpMulti(invocation, ctx)` entry. No `TileTensor` adapter remains.
`TileStorageView::origin` is the logical coordinate addressed by its already
bound base; `ElemOffset` subtracts that view's own origin and uses its explicit
strides. A backing Slice offset has already been applied by bufferization and
must not be added again. `TileLoweringContext` carries schedule and workspace
facts, with no geometry lookup.

`VerifyBlockAccess` consumes the binder's proof for the same operation, slot,
access, storage and complete output iteration region. A normalized block must
be a subregion generated from that iteration region by `MakeOutputAxisBlock`.
Its symbolic required guard must follow from this coverage proof and the
access descriptor's monotonicity, or a dominating runtime assertion; a flag or
an unrelated slot's proof is insufficient. This interface does not weaken the
ordered `MakeSpeCall` reads/writes contract or any kernel ABI.

## 分派总表

`LowerOpMulti` preserves every result and dispatches split/concat explicitly.
Single-output dispatch through `LowerOp` throws for unsupported operations.

`src/core/pointwise_ops.h` maps PIR names to data arity, axis propagation,
operation family and independent Default, Tile and native QDQ candidates.
The table also supplies the enum spelling for EmitC and the typed opcode used
during dispatch. The provider's public candidate set remains independent.
A descriptor does not establish a registered kernel, legal dtype, safe
quantization encoding or valid broadcast. For instance, `pd_op.exp` takes
the Tile unary route only. Default may bind quantized Sub or PRelu, while
Tile binds only Add and Mul among the binary operations. PRelu still
broadcasts slope to data in that order.

Axis propagation follows only the main data operands. Clip has one, even
with both bounds present. Copy, Cast and Requantize preserve the input axes
and retain their separate lowerings. `pd_op.gelu_tanh` is a lowering tag
selected by the `approximate` attribute of `pd_op.gelu`. Logical and bitwise
operations share broadcast geometry and have distinct enum types and kernels.

| pd_op | 判断方式 | kernel 调用序列 |
|---|---|---|
| `pd_op.tanh` / `sigmoid` / `relu` / `exp` / `swish` / `hard_sigmoid` / `hard_swish` / `gelu` / `abs` / `erf` / `sqrt` / `log` / `neg` / `softplus` / `sin` / `cos` | `FindPointwise` | `spekernel_ext::spe_unary_2d` |
| `pd_op.clip` | `FindPointwise`、dtype 和编码 | 非编码形式（全部 11 种数值类型，含 FP16 / FP32）统一走 `spe_clip_2d`，编码形式走 `spe_unary_2d_quantize` |
| `pd_op.logical_*` / `pd_op.bitwise_*` | `FindPointwise`、数据输入数 | 各自的 `spe_{logical,bitwise}_{unary,binary}_2d` |
| `pd_op.cast` | `op->name()` | `spekernel_ext::spe_cast_2d` |
| `pd_op.add` / `subtract` / `multiply` / `divide` / `pow` / `prelu` | `FindPointwise` | `spekernel_ext::spe_binary_2d` |
| `pd_op.conv2d_transpose_mmt4d` | `dyn_cast<Conv2dTransposeMmt4dOp>` | `spe_pack` → public MMT4D → `spe_col2im_2d_nc[_common]` → `spe_conv2d_transpose_finalize` |
| `pd_op.conv2d_transpose_mmt4d_pack_weight` | `dyn_cast<Conv2dTransposeMmt4dPackWeightOp>` | `spe_conv2d_transpose_mmt4d_pack_weight` (module init) |
| `pd_op.conv2d_im2col_mmt4d` | `dyn_cast<Conv2dIm2colMmt4dOp>` | `spe_im2col_2d_nc` → `spe_pack` → `spe_mmt4d` |
| `pd_op.conv2d_expand_im2col_mmt4d` | `dyn_cast<Conv2dExpandIm2colMmt4dOp>` | `spe_im2col_pack_2d`（融合 im2col+pack）→ `spe_mmt4d_quantize` |
| `pd_op.conv2d_direct` | `dyn_cast<Conv2dDirectOp>` | `spe_conv2d_direct_pack` → `spe_direct_conv2d` |
| `pd_op.conv2d_dw` | `dyn_cast<Conv2dDwOp>` | `spe_memcpy2d`(weight 块) → 直接构造输入行表 → `spe_conv2d_dw_nc` |
| `pd_op.conv2d_dw_pack_weight` | `dyn_cast<Conv2dDwPackWeightOp>` | `spe_conv2d_dw_pack_weight` |
| `pd_op.conv2d_mmt4d_pack_weight` | `dyn_cast<Conv2dMmt4dPackWeightOp>` | `spe_conv2d_mmt4d_pack_weight` |
| `pd_op.conv2d_direct_pack_weight` | `dyn_cast<Conv2dDirectPackWeightOp>` | `spe_conv2d_direct_pack_weight` |
| `pd_op.pool2d_avg`（窗口） | `dyn_cast<Pool2DAvgOp>` | 直接构造输入行表 → `spe_pool2d_avg_nc` |
| `pd_op.pool2d_max`（窗口） | `dyn_cast<Pool2DMaxOp>` | 直接构造输入行表 → `spe_pool2d_max_nc` |
| `pd_op.poolnd_global_avg` | `dyn_cast<PoolNdGlobalAvgOp>` | `spekernel_ext::spe_reduce_nc<..., ReduceMean>`（浮点 NHWC） |
| `pd_op.poolnd_global_max` | `dyn_cast<PoolNdGlobalMaxOp>` | `spekernel_ext::spe_reduce_nc<..., ReduceMax>`（NHWC） |
| `pd_op.se_module` | `dyn_cast<SEModuleOp>` | 扩展 GAP → `spe_mv` → Activation0 → `spe_mv` → Activation1 → tiled `spe_binary_2d(MUL)` |
| `pd_op.matmul_mmt4d_pack_weight` | `dyn_cast<MatmulMmt4dPackWeightOp>` | `spe_pack` |
| `pd_op.layer_norm` | `op->name()` | `spekernel_ext::spe_layernorm_nc` / `spe_layernorm_quantize_nc`（按 worker 的完整归约行调用；见 [layer_norm 一节](#pd_oplayer_norm)） |
| `pd_op.gather` | `op->name()` | Native logical scalar/ND indices; boundary-input SPMD mapping and strided spe_gather output copies. |
| `pd_op.matmul_mmt4d_constant` | `dyn_cast<MatmulMmt4dConstantOp>` | `spe_pack`(A) → `spe_mmt4d` / `spe_mmt4d_transb`（packed rhs 由 `module_init` 预打包） |
| `pd_op.matmul_mmt4d` | `op->name()` | `spe_pack`(rhs, 每 batch 一次) → 每 m-block `spe_pack`(lhs) → 每 n-block `spe_mmt4d` / `spe_mmt4d_transb` |
| `pd_op.split`（多输出） | `op->name()` | 零拷贝 empty body（section = source 的 offset+stride view）；**导出为 graph output 的 section 由前端 copy op 承担**（见下） |
| `pd_op.concat` | `op->name()` | 零拷贝 empty body（producer 写侧 offset+stride view）；**绑定调用方端口的 input 由前端 copy op 承担**（见下），其余不可重定向 input 仍物化 |

> SpineGraph 导入时按 ONNX Pool 类型直接选择上表四类 op，动态维度不影响此分类。
> `SpineOpSpecializationPass` 只补充 `mb`/`nb` 和 pad 准备，保留类型及固定输入槽位。
> 窗口 avg/max 使用 `_nc` 行表。普通和量化全局池化在 NHWC 下按行归约，在 NCHW 下沿尾轴归约。
> `pd_op.conv2d_dw` 的 weight 由 `Conv2dDwPackWeightOp` 先转置+分块成 `[NC,KH,KW,NB]`，
> 与 mmt4d pack 一样由 `PrepackHoist` 提升进 `pd_op.module_init`。

约定（贯穿全文）：
- `mb/nb/kb` 是 mmt4d 分块；`K = kh*kw*ic`（conv 规约维），`kc = ceil(K/kb)`，`nc = ceil(oc/nb)`。
- 三个 conv algorithm op 都保存必需的 `output_channels` 属性。Build 只接受 rank-4
  NHWC/NCHW output shape 且要求 C>0。Result tensor types retain full logical dimensions
  through grouping; `output_channels` explicitly records the algorithm contract.
  packed weight 的 `nc*nb` 只是向上补齐后的存储容量,不能反推逻辑 OC;depthwise 还要求
  feature full C、`output_channels` 与 packed `[KH,KW,C]` 的 C 相等。
- specialized conv algorithm op 使用固定五槽 operand ABI：`feature / packed weight / bias / min / max`。
  当前 specialization 只处理 bias 实际存在的 generic conv；`min/max` 槽可为空，bias-less generic conv
  保持未 specialized，不进入这三类 algorithm op/lowering。
- **dwconv/pool 的 `mb` 是输出 W 分块、`nb` 是通道分块**（`DecideInnerTileNC` 产出：`nb = vlen/元素位宽`，
  `mb` 固定 8），与 mmt4d 的 mb/nb/kb 语义不同，别混。
- runtime 参数（几何/偏移/stride/epilogue 值）全部由 lowering 以显式表达式装配进
  `ir::Call` 的 `reads`（数组用 `MakeSpeArray`，epilogue 用不可变链）；`spe.*` attr 只保留
  selector/template 元数据（dtype、block、kernel_shape、epilogue_type）。codegen 只做
  namespace/模板选择与有序渲染，不做策略判断，也不重建任何 runtime 参数。
- mmt4d/reduce 的偏移/stride 单位为**字节**；NC 窗口 kernel（dwconv/pool）的 stride 为**元素单位**
  （kernel 内做 `T*` 指针运算），二者在 codegen 分支各自按单位发射，勿混。

---

## 前端导入与 HardSwish 结构融合

`SpineGraphImporter` 将 ONNX `HardSigmoid` / `HardSwish` / `Cast` 分别导入为
`pd_op.hard_sigmoid` / `pd_op.hard_swish` / `pd_op.cast`。属性在 dialect 边界完成规范化：

- `HardSigmoid.alpha/beta` → `slope/offset`；属性缺失时物化 ONNX 默认值 `0.2/0.5`。
- `Cast.to` → `DataTypeAttribute dtype`；目标类型取已校验的输出张量元素类型，避免重复维护 ONNX dtype 枚举表。
- `HardSwish` 无属性。

backend capability 在导入前按实际 kernel 闭包过滤：HardSigmoid/HardSwish 只声明同型 f16/f32；Cast 只声明
已注册的 `f32/f16/u8/s32/s64` 精确输入输出组合，避免 unsupported dtype 进入 region 后才在 lowering 失败。

`RunPassesFrontendCommon` 在通用管线（shape / QDQ / 常量折叠 / transpose 简化）之后、identity clean
与 DCE 之前插入
`ExternalPortCopyPass`：**原子视图 op（`pd_op.concat` / `pd_op.split`）只与内部、可重定向的 buffer 交换存储**，
任何绑定调用方端口（graph input 或 graph output）的 concat 操作数、split 结果，都在该条边上物化一个显式
`pd_op.copy`，视图 op 自身保持纯别名。详见下面 split/concat 章节的「调用方端口适配」。

`RunPassesFrontendCommon` 复用 `SwishFusionPass` 同时处理两种模式（Mul 两个输入顺序均可，激活输出允许
QDQ round-trip）：

```text
x * Sigmoid(x)                         -> Swish(x)
x * HardSigmoid(x, slope=1/6, off=.5) -> HardSwish(x)
```

第二条仅在 `slope≈1/6 && offset≈0.5` 时成立；ONNX HardSigmoid 默认 `slope=0.2` 与 HardSwish 不等价，
不得融合。替换通过统一的 graph-output 重定向完成；激活或 QDQ 仍有其它消费者时保留原节点。

---

## pd_op.conv2d_expand_im2col_mmt4d

### profile

```
input  X    [N, H', W', 4]      pd_op.permute_expand_single_axis 的产物：已 NCHW→NHWC、已做空间
                                padding、通道已按 channel_align=4 补齐（补 input zero point）
input  Wp   [nc, kc, nb, kb]    已 pack 的权重；K = kh * kw_expand * 4（零扩展后的归约域）
input  B    [oc]                bias（f32）
input  Pad  [ic]                尾部填充值（operand 5）
output Y    [N, OH, OW, OC]

K = kh * kw_expand * 4, kc = ceil(K/kb)
```

`kernel_size` 存的是**扩展后**的 `[kh, kw_expand]`（3x3→4、7x7→8；6x6 在 K1 保持 6，在 K3 扩展为 8），
`paddings` 恒为 0 —— padding 由生产者拥有，lowering 会断言这一点。因为输入已经补齐到
`padded_w >= (OW-1)*stride_w + kw_expand`（允许未使用的 stride 尾列），用扩展 kernel 在补齐输入上跑普通输出尺寸公式
恰好得到真实卷积输出，调度侧的几何推导因此成立。动态宽度重推导时，右 padding 不小于当次逻辑右 padding，不能用负 padding 裁剪输入尾列。

### 调度契约

循环嵌套只有 `[n, oh]`：**W 与 C 从不切分**。融合 pack 每次写整条对齐的输出行，
`output_shape[1]` 就是它解码行序号的除数；`oh` 是唯一的宏步轴，一次覆盖若干输出行
（M = 行数 × OW）。权重没有 per-block staging 形态——没有 `ocb` 循环就没有更小的重复切片——
放得下就整份 memcpy 进 TCM（在全部循环之外），放不下就由 compute 直接从 DDR 读。

生产者已填充空间 padding，lowering 将 `spe_im2col_pack_2d` 的 `pad_left`、`pad_right`、
`pad_top` 和 `pad_bottom` 都设为 0。尾块仍需要填充值，`pad_raw` 传入 `module_init`
结果 buffer 的真实地址。

## pd_op.conv2d_im2col_mmt4d

### profile

```
input  X    [N, H, W, C]   （NHWC）或 [N, C, H, W]（NCHW，data_format 决定）
input  Wp   [g, nc, kc, nb, kb] 或 [g, nc, kc, kb, nb]（perm_inner）  已 pack 的权重（PrepackHoist 在 module_init 里 pack 好）
input  B    [oc]                bias（specialized 路径固定存在）
input  Pad  [ic]                窗口填充值（逐输入通道；operand 5。specialization 物化全图共享的
                                dtype 级 [max_ic] 零向量（单值 pd_op.assign_value），PrepackHoist 搬进
                                module_init：init 函数 alloc 输出 buffer 并用一条 spe_fill_n 填零，
                                forward 的 pad 槽引用该 init result、kernel 读真实 buffer 指针。
                                Stage-2 int8 uses F_zp as the fill value; see qdq_representation.md. Pad geometry uses
                                paddings 属性）
output Y    [N, OH, OW, OC]

K = kh*kw*ic, kc = ceil(K/kb), nc = ceil(oc/nb)   （grouped 时 ic = IC/group、ocg = OC/group，见 §grouped conv）
block = {mb, nb, kb}（读自 Conv2dIm2colMmt4dOp 的 mb()/nb()/kb()）
perm_inner（读自 op 的 perm_inner()，DecideInnerTileMMT4D 产出）
epilogue: ordinary bias+clip=136 (INT8 REQUANT=140); IME2 HP bias+clip=192 (INT8 HP_REQUANT=224).
```

Specialization owns the full epilogue mask and chooses the matching block;
lowering forwards both. See the
[HP epilogue contract](qdq_representation.md#dense-hp-epilogue-contract)
for selection, half-parameter preparation and per-group byte strides.

权重已在 `pd_op.conv2d_mmt4d_pack_weight`（module_init）里 pack 成 `[nc,kc,nb,kb]`（或
`perm_inner` 时的 `[nc,kc,kb,nb]`），conv 体内**不重复 pack 权重**；epilogue（bias/relu/clip）
**fused 进 mmt4d 调用**，不单独发 elementwise pass。独立的 `pd_op.relu`/`pd_op.clip` 由
`SpineEpilogueFusionPass` 折叠进 min/max 槽（relu 的 0 bound 与 specialization 解析 activation
产出的常量 bound 都是单值 `pd_op.assign_value`，与 pad 填充向量共用 init 路径。clip 的
runtime initializer bound 按原值填入。lowering 对非空 min/max 槽一律 `Load(tensor,0)` 运行时
读取，恒不再有 forward 侧常量折叠形态）。

The local `EpilogueSlots` table admits ReLU on floating Direct2D, Conv2D
MMT4D and constant MatMul. Clip fusion covers Conv1D/2D/3D MMT4D, expanded
Conv2D, Direct1D/2D and depthwise Conv2D. Both patterns require a private
producer result and rebuild at the activation, retaining all algorithm
attributes, input preparation edges and the original producer provenance.
ReLU supplies a zero lower bound. Each exported occurrence of the activation
result follows the replacement. INT8 producers may consume a five-slot encoded Clip or the
private `Conv -> DQ -> Clip -> Q` form. Bounds must be compile-time scalars;
Conv output, Clip input and Clip output must have equal per-tensor F32 scale
and I8 zero point. The typed preparation DAG supplies the original encoding,
including HP; prepared column scale and an absent HP output-zp slot are not
substitutes for that encoding. Shared/exported intermediates prevent fusion.

Each real bound becomes
`saturate_i8(round_to_nearest_even(bound * (1 / Out_scale)) + Out_zp)` with F32
reciprocal arithmetic, then occupies an existing F32 scalar min/max slot.
Successive clamps compose in execution order, including disjoint intervals;
they are not intersected. Reversed bounds normalize to the maximum bound.
Quantized Clip keeps dynamic bounds or changed encodings explicit.
Floating Clip can forward one or both runtime tensor bounds when no earlier
clamp requires composition and no attribute-only bound would be lost.
Invalid constants never become runtime bounds. INT8 lowering loads code bounds into
`MinMaxClip.min_value/max_value`; omitted bounds use -128/127. Preparation,
scale, correction and scheduling are preserved by activation fusion.


`perm_inner=true` 时（fp32 RVV 场景，`mb=8/nb=32/kb=8`）rhs inner tile 从 `[nb,kb]` 转置成
`[kb,nb]`，mmt4d 走 **`spe_mmt4d_transb`**（rhs 转置读法），否则走 `spe_mmt4d`。这是决策层
`DecideInnerTileMMT4D` is the single decision point for `mb/nb/kb`, packing
permutation and `InnerTile.hp_epilogue`. Ordinary and expanded Conv both use
the original Conv input channels before packing/expansion. For INT8,
specialization also proves every constant requantization scale safe using the
shared Default numerical policy and original per-group filter reduction K.
Constant INT8 requant MatMul uses the same proof with its original logical K
and N (respecting `transB`), without the Conv channel-count limit.
The decision consumes that explicit proof before selecting HP and its M block;
no proof means ordinary precision. Specialization materializes the decision
without overriding the block or epilogue. See the
[HP admission contract](qdq_representation.md#dense-hp-epilogue-contract). Floating/runtime-RHS MatMul and real-output DEQUANT retain their existing epilogues;
direct/depthwise keep their separate capability decisions. Expanded Conv follows the same target block instead of forcing the wide-vector
block on narrow targets. K1/X100 uses 8x16x8; K3 uses 16x32x16 or eligible HP
32x32x16. Its C4-expanded kernel width aligns to KB/4, so K1's 6x6 stays 6x6
while K3 uses 6x8. The narrow fused pack exports scalar 3x4/6x6/7x8 and RVV
for the same shapes. RVV 3x4 and 6x6 use runtime VL, and RVV 7x8 uses VLEN256.
The narrow matrix exports IME1 REQUANT and FP16/FP32 DEQUANT on its own
8x16x8 block.

Before preparation, the decision checks the selected block, inner order,
output dtype and epilogue against the artifacts used by dispatch. Conv and
MatMul use their respective weight pack contracts. ConvTranspose checks
its own weight pack and the tap matrix with the NONE epilogue. Accelerated
selection uses the target architecture and device kit capabilities. When
a selector returns a scalar namespace, the matrix and pack checks consult
the corresponding scalar factories. An unavailable HP tuple falls back to
the ordinary block and epilogue together.

`InnerTile.perm_inner` 一路 materialize 到 op 属性、再由 lowering 选 kernel 名、codegen 拼
模板名的完整链条。

### strategy

```text
input storage X, packed Wp, bias B; output TileOutput Y
for each nonnegative output ordinal selected by the frozen loop schedule:
    block = MakeOutputAxisBlock for Y.iteration_region on each axis
    n_start = block's logical output C begin
    window = NormalizeWindow2D(X, feature_access, block, fixed N/C, input H/W axes)
    VerifyBlockAccess(invocation, feature_slot, access_id, window)
    im2col(base=window.base, o_start={0,0}, size=active H/W,
           pad={window.valid_h_begin,window.valid_w_begin}, input element strides)
    pack initialized im2col rows into the existing blocked A layout
    mmt4d reads the logical weight/bias block selected by n_start
          and writes Y.storage at block's absolute logical point
```

上述为调用顺序，完整 ABI 参数和元素/字节单位以 [spe_kernel.md](spe_kernel.md) 为准。
物化窗口与 1x1 直 pack 的原有容量、连续性及冻结 schedule 限制继续保留。

- 中间 `temp_im2col[mb,K]`、`temp_pack[1,kc,mb,kb]` 是 group-local scratch（`MakeTempTensor`，
  按 source op 地址后缀命名，避免同 region 两个 conv 撞名），tile-local offset 0。
- im2col 全部 11/17 个 runtime 参数由 lowering 显式装配进 `reads`（`i_size`/`i_stride`/
  `o_start`/`o_size` 为 `MakeSpeArray` 数组值，`i_stride` = `{in_ih_stride, in_iw_stride}` 元素
  单位）。The fixed-geometry ABI requires unit dilation and an explicit instance
  reported by `IsSpeIm2col2dNcSpecialized(dtype, kh, kw, sh, sw)` in the artifact
  inventory. Otherwise lowering selects `spe_im2col_2d_nc_common` and supplies
  `kh/kw/sh/sw/dh/dw` as runtime arguments; a scalar namespace fallback alone
  does not prove that a template symbol exists. `data_col` stays a contiguous
  local `[oh*ow, kh*kw*group_channels]` buffer.
- A 矩阵（lhs）pack 恒 `perm_inner=perm_outer=false`（`[mb,kb]` 行主序），**不随 perm_inner 变**；
  只有 rhs（weight）的 inner tile 布局转置。
- `n_start` 及 packed-weight block/bias 选择使用 global logical C；output base 的 C 使用
  `logical_c - Y.storage.origin[C]`，output row stride 来自实际 buffer view，默认值只取静态物理 shape。
  逻辑 `output_channels` 绝不能充当 per-strip scratch 的 fallback stride。**grouped conv 例外**：
  见 §grouped conv —— 权重块索引与 `n_start`（epilogue 的逐通道向量）改用 group 内局部坐标。

---

## pd_op.conv2d_direct

`QueryDirectConvCapability` selects the complete legacy target/geometry/dtype
contract before weight preparation. K1 INT8 uses m8n16k8 for 3x3 S1/S2,
with REQUANT INT8 or DEQUANT FP32 output. K3 uses m16n32k8 for FP16
3x3 S1/S2, and m16n32k16 for INT8 3x3 S1/S2 or 7x7 S2.
All Direct2D cases have dilation1. Two-dimensional 5x5 S1 is temporarily
excluded from Direct selection for every channel count and uses ordinary
MMT4D, including its own weight preparation, in both Default and
TileCompiler. The Direct kernel exports remain available; rank-one K1 KW5 S1
is unaffected. The pass also checks the existing
per-group feature residency floor. Ordinary epilogues are selected explicitly;
output offsets and pitches use output storage width independently of INT8 input.
Quantized artifact lookup validates the complete block/geometry/output/epilogue tuple.
Weight and feature packing must both be available before Direct is chosen.
An unavailable Direct candidate leaves the ordinary MMT4D path eligible.

Shared Stage2 also defines `pd_op.conv1d_direct` with NWC/NCW rank-three
activations and `pd_op.conv1d_direct_pack_weight` producing
`[G,NC,KC,KW,NB,KB]`. K1 static INT8 uses the existing 1xKW Direct2D ABI;
K3 INT8-to-FP32 uses the existing Direct1D ABI and dilation-residue packing.
Default has a width-based consumer. TileCompiler downstream rank-one
scheduling/lowering remains unsupported, as with rank-one MMT4D; it must fail
at the unsupported-op boundary rather than reinterpret the op as rank four.

DirectConv may read its packed RHS from DDR, copy it into tile-local TCM,
or consume existing prepared TCM storage. Local staging is selected jointly
with macro steps and frozen in `staged_read_operands`; it is not a lowering
fallback. DDR uses the bound operand origin plus `ConvGroupWeightBlock`'s
global packed block offset exactly once. Local block copies use offset zero;
whole staged/prepared weights retain their existing group-local addressing.

Direct convolution accepts both DDR feature boundaries and group-local halo
scratch. Its pack input uses `NormalizeWindow2D` with the original operand
access and the output logical block. Batch/channel select a verified base point;
requested-frame starts and semantic bounds adapt to the existing pack ABI. A non-materialized pack depends on N/H/W;
a materialized one-batch window has no runtime N dependency.

Direct 的 H/W halo 均由窗口基址携带。循环变量保持非负 ordinal，实际起点为
`window_start + ordinal * macro_step`，因此带 H halo 时仍可选择多行 pack；
尾块长度按尚未偏移的 ordinal 截断。声明层与 lower 共享该坐标约定。

direct conv 与 im2col family 共享同一 channel 坐标契约。feature 先由
`spe_conv2d_direct_pack` 生成 `[kc,mb,kb]` sliding blocks，再由
`spe_direct_conv2d` 读取 packed `[nc,kc,kh,kw,nb,kb]` weight。对每个 output C block:

```
c_block  = MakeOutputAxisBlock(Y.iteration_region.axes[C], ocb, nb)
c_global = c_block.logical_begin
c_phys   = c_global - Y.storage.origin[C]
n        = min(c_block.active_count, output_channels-c_global)

weight block / bias / kernel n_start = c_global
output pointer C                     = c_phys
output strides                       = buffer strides, else physical output shape C
```

因此 channel-first 的第二 strip 会读取第二个全局 weight/bias block,但仍从该 strip
scratch 的物理 C=0 写起。`nc*nb` 仍只代表 padded packed capacity,不是 logical OC。

---

## grouped conv（`group > 1` 的 `pd_op.conv2d_im2col_mmt4d` / `pd_op.conv2d_direct`）

### 模型

grouped conv 是 `group` 个**互相独立**的卷积问题共享一个输入张量与一个输出张量：
group g 读输入通道 `[g*icg, (g+1)*icg)`、写输出通道 `[g*ocg, (g+1)*ocg)`
（`icg = IC/group`、`ocg = OC/group`；ONNX 权重 `[OC, IC/group, kh, kw]`）。
这次划分只有**一个**实现点：`hlir/spe/conv_group.h`。它导出的 per-group 几何被三处消费 ——
权重 pack（`transform.cc`，packed 加 leading `g` 轴）、两个 conv lowering（`nn.cc`）、
以及 TCM 预算与 schedule facts（`spmd_temp_buffer_interface.cc` /
`spine_loop_schedule_analysis.cc`）。

### 两条规则

**规则 1（tile 对齐）**：任何包含 grouped conv 的 fusion group，其 C 轴 tile 的**对齐**取
`lcm(原有 nb 对齐, 每个 grouped 成员的 ocg)`（`spine_group_cluster_pass.cc::GroupChannelTileAlignment`
+ `GroupChannelExtent`）。于是每个 C tile（含末块）覆盖**整数个** group —— `OC` 与 `nominal`
都是每个成员 `ocg` 的倍数。多个 grouped 成员取 **lcm 而非要求相等**：tile 的 C 窗口只要对
每个成员都是整数组即可，各成员在自己的 group 循环里按自己的组数跑。
这条是 group 级事实：tile 是 group 输出上的一个矩形，成员各自按自己的 `group` 属性分块会让
消费者的读窗超出生产者的 core，被 `spine_group_window_plan.cc` 的 `kIncompatibleTileOwnership`
拒绝（「只有 spatial 轴可以多产 halo；全通道规约是 cut」），所以它对**每个成员**一致。

**规则 2（group 是循环，不是 tile）**：tile 归哪个 worker 由 `grid × parallel_loop_size` 决定，
这个预算可以**小于** group 数（单线程一次执行只有一个 tile），所以一个 tile 可能覆盖多个 group。
group 因此是 lowering 里的一层循环（`LowerConv2dIm2colMmt4d` / `LowerConv2dDirect` 的
`emit_group`），每次迭代是一个自洽的卷积问题：自己的窗口、权重块、epilogue 向量与输出切片。
该循环变量用 `DeclareTileOutputOrdinal` 声明边界（与调度轴同一套认证）—— group 坐标会进入
block predicate，未认证的 block 坐标无法被证明。

调度器、declarer、冻结决策、SPMD 网格、窗口/融合分析看到的都是「输出通道数为 ocg 的普通
conv」，**没有任何 group 概念**：declarer 拿到的 C extent 被换成 `ocg`（`extent[c_axis]`），
其余照旧。

### per-group 的问题声明（declarer）

tile 的 C 窗口可能跨多个 group，但**每个 declarer 声明的都是单个 group 的问题**：
`loop_schedule_declare.cc` 的 `ProblemChannelExtent(tile_extent, ax.c, GroupProblemChannels(op))`
把 C extent 夹到 `ocg`，N block 数 `nc`、N macro step 与整权驻留容量规则随之都按单 group 计。
这一步放在 declarer 内部（而不是各调用点）是刻意的：search 侧的 `NominalExtent(plan)` 给的是
tile extent，lowering 侧给的是同一条 tile extent，两边只有在这里夹一次才会一致——否则 stamped
decision 会在两边不等式下被重放。

同一规则适用于**逐通道 epilogue 向量的暂存定价**：
- bias 的 pad（`BiasPadBytes`）按 `ocg` 而不是 `OC` 计 —— 真实模型里 `OC % nb == 0` 但
  `ocg % nb != 0`，按 `OC` 计会**声明不需要暂存**，而 lowering 仍需要，于是 pad buffer 被分配但
  从不填充（读到未初始化的 shared memory）。
- int8 的 scale pad（`DeclareDenseSchedule` 的 `problem_channels`）同理按 `ocg` 计。

### per-group 寻址（lowering）

group 索引是 loop-local 表达式 `g = tile_c_begin / ocg`（`group == 1` 时恒 0，因此
普通 conv 的 channel **strip**（C 轴的 tile 位移）不会被误当 group）：

| 量 | 表达式 | `group == 1` 时 |
|---|---|---|
| 问题输出通道 | `ocg` | `OC` |
| 问题输入通道 / `K` | `icg` / `kh*kw*icg` | `IC` / `kh*kw*IC` |
| packed 权重块索引 | `g*nc + (c % ocg)/nb`（`nc = ceil(ocg/nb)`） | `c/nb` |
| 特征窗口通道原点 | `g*icg` 元素（`NormalizeInvocationWindow` 的 `channel_offset`） | 0 |
| 整权 TCM 暂存块偏移 | `(c % ocg)/nb`（该缓冲只装这一个 group） | `c/nb` |
| epilogue `n_start` | `c - g*ocg` | `c` |
| bias / scale 基址 | `+ g*ocg` 元素（逐通道稠密，内核按 group-local `n_start` 索引） | 原基址 |
| correction（col_sum）基址 | `+ g*nc*nb` 元素（按 block 分块存储，`[g*nc, nb]`） | 原基址 |

实现落在 `src/paddle/cinn/hlir/spe/conv_group.h`：`ConvGroupProblemChannels(op)` 是
`group`+`output_channels` 两个属性变成 `ocg` 的**唯一**地方（declarer、budget、lowering
都从这里取），`ConvGroupWeightBlock` / `ConvGroupBlockBegin` / `ConvGroupFeatureOffset` /
`ConvGroupLocalChannel` 是上表的表达式。

`g` = tile 的起始 group + group 循环变量（loop-local），`c` = 该 block 的全局输出通道起点。
bias/scale 稠密而 correction 分块，所以两者在 `nb ∤ ocg` 时的 group 偏移**不同**。

- `nb ∤ ocg` 时 `g*nc + (c % ocg)/nb` 与 `c/nb` **不等**，所以权重块索引必须显式构造，
  不能沿用 `c/nb`。
- bias 与 quant scale 的补齐（`ocg % nb != 0`）改成**按 group**：缓冲长度 `ceil(ocg/nb)*nb`、
  源指针 `+g*ocg`。mmt4d 的 epilogue 每 block 读满 nb 个 bias（kernel ABI），跨出 group 会读到
  邻 group 或张量尾；直接卷积按 `valid_n` 读，但两条族统一按同一规则补齐。
- **grouped conv 不参与 prepared 常量**（`ConvPrepareCandidates` 返回空）：prepared 权重是整张
  packed 张量、prepared bias 是整张逐通道向量，而 declarer 按**单 group** 定价，两者粒度不一致。
  代价是每个 tile 在 tile body 内自行暂存本 group 的权重（`weight_full_fits` 与暂存布局因此一致）。

### fail-loud 约束

- specialization：`input_shape[C] == filter_shape[1] * group`，否则报错（导入畸形）。
- op Build：`OC % group == 0`；`ic_expand != 0` 要求 `group == 1`（expanded 融合 pack 是
  group-1 算法）。
- lowering：grouped conv 不得出现 `weight_prepared` / `bias_prepared`。

---

## pd_op.conv2d_dw

### profile

```
input  X    [N, ih, iw, cin]   （NHWC）
input  Wp   [nc, kh, kw, nb]   已 pack（转置+分块）的 weight（Conv2dDwPackWeightOp 产出 [NC,KH,KW,NB]）
input  B    [cin]              bias（specialized 路径固定存在）
input  Pad  [cin]              逐通道填充值（operand 5），INT8 按输入零点填充，nullptr 表示存储值 0
output Y    [N, oh, ow, cin]   （group == cin == cout）

block = {mb, nb}（DecideInnerTileDepthwise 产出，mb = 8，从 Conv2dDwOp 的 mb()/nb() 读取）
epilogue = ADD_BIAS_MINMAXCLIP (float) or ADD_BIAS_MINMAXCLIP_REQUANT (INT8)
```

`DecideInnerTileDepthwise` starts with NB16 on RVV and considers NB32, NB64
and NB128 in order. The next tier must fit `min(128, 2 * VLEN_bits / element_bits)`,
and `cin` must exceed the midpoint between the current and next tiers.
For example, VLEN256 allows NB16 for FP32 and NB16/32 for FP16. A target
without RVV selects NB32 through 48 channels and NB64 above that. Specialization
checks the weight pack, target LMUL capacity and either the fixed or
runtime-geometry compute instance before passing the same `nb` to weight
packing and `Conv2dDwOp`. ColSum and channel-loop
preparation derive their shapes and strides from that packed layout. Pooling
uses its own NC policy. All four depthwise tiers register 7x7/s1/d1 for
FP32, FP16 and signed INT8.

`group == cin == cout`：每个输出通道是**同一**输入通道上的 `kh*kw` 窗口 gather，无跨通道规约。
weight 在 `pd_op.conv2d_dw_pack_weight`（module_init）里从 `[ic,kh,kw]` 转置成分块的
`[nc,kh,kw,nb]`（`nc = ceil(ic/nb)`，尾块零填充），conv 体内
**不重复转置**。gather（input）与 write（output）坐标空间通过 `ih_stride/iw_stride` vs
`oh_stride/ow_stride` **彻底解耦**——input full + output tile 的错位（efficientnet）不再读错段。

### strategy

```
input X[N, ih, iw, cin], Wp[nc, kh, kw, nb], B[cin]
output Y[N, oh, ow, cin]

# 轴模式与 im2col conv 对齐（n/oh/wi/ocb）：oh 基块 1、宏步可折到整窗（多行调用）；
#   wi 基块 mb、宏步可折到整行；ocb 基块 nb、宏步钉死 1（RVV 快路径 SetVl(cin)<=nb 的
#   ABI 规则）但可 interchange 外提。冻结的 halo 宏步资格保持原约束；
#   逻辑 halo 起点属于 output interval，不属于 ordinal。
for n   in [0, n_ext):
  for oh in [0, ceil(h_ext / h_tile)):       # H 宏步（基块 1）
    for wi in [0, ceil(w_ext / m_tile)):      # W 宏步（基块 mb）
      for ocb in [0, ceil(cin_ext / nb)):     # channel block（固定 nb）
        h_block = MakeOutputAxisBlock(Y.iteration_region.axes[H], oh, h_tile)
        w_block = MakeOutputAxisBlock(Y.iteration_region.axes[W], wi, m_tile)
        c_block = MakeOutputAxisBlock(Y.iteration_region.axes[C], ocb, nb)
        oh_base = h_block.logical_begin
        ch_global = c_block.logical_begin
        h_count = h_block.active_count
        w_count = w_block.active_count
        c_count = min(c_block.active_count, output_channels-ch_global)

        # weight 驻留三态（声明器 weight_full_fits 容量规则的单一出处）：
        #   prepared —— group_prepare 每 worker 一次整份 [NC,KH,KW,NB] + [cin] bias
        #               （dwconv kernel 只读本块 cin 个 bias，无 mmt4d 家族的
        #               nb 宽读，prepared bias 无需补零布局）；
        #   per-block —— 循环体内 spe_memcpy 拷当前块（deps {ocb}，ocb 外提后
        #               每 tile body 一次；拷整块 padded [KH,KW,NB] 平面，尾块
        #               c_count < nb 原样 verbatim——kernel weight ABI 即此布局）。
        #   （whole 未 prepared 的整体 staging 分支与 conv 家族同构，防御性保留。）
        weight_ptr = prepared ? (prepared_buf + (ch_global/nb)*KH*KW*NB)
                              : weight_tmp       # per-block 块内偏移 0

        # ---- 两类 FeatureSource 都直接构造输入行表 ----
        # kDdr（group boundary）与 kTcmScratch（group-local producer）均在原输入上
        #   构造行表：零 feature copy、零 feature temp、零 staging variant。
        # FeatureSource 只校验输入 residency 与 search stamped topology 一致；
        #   窗口语义（null 行 / 有效列范围）由图像位置推导。
        # 行表长度 = (h_tile-1)*sh + (kh-1)*dh + 1：一个指针指一行 [W, C] 输入，
        #   **可超过 kernel h**（kernel 按 input_rows[ohi*sh + khi*dh] 索引，
        #   多行调用与历史 oh==1 调用同一 ABI）。
        valid_w_begin/end = NormalizeWindow2D 给出的 requested-frame 语义有效列范围
        input_rows[i] = valid_row && valid_w_begin < valid_w_end ? (行 i 的 valid_w_begin 列指针) : nullptr
        pad_ptr = Pad ? Pad + ch_global : nullptr

        # v2 行表 ABI 共 14 个参数
        n_point = MakeOutputAxisBlock(Y.iteration_region.axes[N], n, 1).logical_begin
        out_base = Y.storage.ElemOffset({n_point, oh_base, w_block.logical_begin, ch_global})
        spe_conv2d_dw_nc<nb, kh, kw, sh, sw, dh, dw, epilogue>(
            input_rows, weight_ptr, Y + out_base,
            (h_tile-1)*sh+(kh-1)*dh+1, valid_w_begin, valid_w_end,
            iw_stride, c_count, h_count, w_count, oh_stride, ow_stride, epilogue_ptr, pad_ptr)
```

- weight 驻留三态：per-block 经 `spe_memcpy`（scalar，字节单位）一次拷贝——packed `[NC,KH,KW,NB]`
  的 channel block（`ch_global/nb` 号块）是连续的 `[KH,KW,NB]` 平面，**整块 verbatim** 拷进
  `[KH*KW, NB]` 的 temp（kernel 的 weight ABI 就是这个 padded 布局：tap 步长 NB、只读每 tap
  前 cin 个通道；按 c_count 截断字节会把尾块 tap 交错排错）；prepared 时整份常量集
  （weight+bias）在 group_prepare 段每 worker 搬一次，compute 以
  `prepared_buf + (ch_global/nb)*KH*KW*NB` 折全局通道块寻址（与 conv 家族 rhs 偏移同规则），
  epilogue 的 bias 基址切到 prepared 缓冲（`bias + ch_global` 结构不变）。
- depthwise 的 full C 取 feature `logical_domain.axes[C].size`，并与 `output_channels`、packed weight 的
  `NC/KH/KW/NB` 交叉校验。global C 选择 weight/bias 并做 tensor-end clamp；output 用自己的 physical
  offset/stride；input 按 descriptor 映射逻辑点，再减自身 storage origin 转换物理位置。
- **行表统一两种 residency 来源**（DDR group boundary / TCM scratch）：两者都直接寻址，kernel 只见
  `input_rows + input_row_count + valid_w_*`，无 `ih/ih_stride/row_offsets`——语义有效性与
  物理可读性分离（边界无效位置不进 tap：avg 除数、max 累加器、dwconv FMA 都按
  **语义**有效性判定）。
- dilation（`dh/dw`）进 tap 索引（`khi*dh / kwi*dw`）与模板参；`count_include_pad` / `ceil_mode` /
  `padding` / `data_format` 由 specialization + importer 全链路保留。
- `spe_conv2d_dw_nc` 的 runtime 参数全走 **read arg**；几何（`nb/kh/kw/sh/sw/dh/dw`）与
  `epilogue_type` 走 `spe.*` 模板 attr——symbolic tile extent 不强制 `as_int64`。
- **oh/wi 宏步与 prepare 声明在 `DeclareDwConvSchedule`**（与 fusion search 共享的单一事实源）：
  `oh`/`wi` 的 `max_scale` 仅在常量 extent 下放开（halo 或 symbolic 边界尾夹回基步）；feature
  read（DIRECT 原地读）随 `{oh, wi}` 缩放；`weight_full_fits = staged 常量集 <= TCM`
  （DIRECT 无 feature staging，无 conv 家族的 min-feature 项）。`conv2d_dw` 在
  `spmd_temp_buffer_interface` 注册 Conv 接口（此前 Identity——无 prepare 候选、A 级恒 0），
  prepare 候选 = weight + bias（bias 不补零）。

---

## pd_op.conv2d_dw_pack_weight

### profile

```
input  W    [ic, kh, kw] 或 [ic, 1, kh, kw]   depthwise 权重（ONNX 常为 rank-4，第二维 == 1）
output Wp   [nc, kh, kw, nb]                   packed（转置+分块）布局，供 spe_conv2d_dw_nc 消费
```

纯数据搬移：`[IC,KH,KW] → [NC,KH,KW,NB]`（`nc = ceil(ic/nb)`，尾块零填充），**无 mmt4d blocking**
（depthwise 无跨通道规约，`nb` 只是 channel 分块）。由
`PrepackHoist` 从常量 weight 的 conv 里 hoist 进 `pd_op.module_init`，dispatch 时一次性转置。

### strategy

```
input W[ic, kh, kw]
output Wp[nc, kh, kw, nb]

spe_conv2d_dw_pack_weight<T>(W, Wp, ic, kh, kw, nb)    # 转置 [ic,kh,kw] → [nc,kh,kw,nb]
```

- kernel-ext header-only：四重循环 `b/khi/kwi/c`，`Wp[((b*kh+khi)*kw+kwi)*nb+c] = cc<ic ? W[cc*kh*kw+khi*kw+kwi] : 0`。
- init 侧：lowering 显式装配 6 个 runtime 参数（`W, Wp, ic, kh, kw, nb`）进 reads；codegen 在
  `SpineTileCompilerInit` 段用统一的结构化渲染器发射（HostArch 选 host 安全 namespace），
  `size` 取 packed 输出 buffer 的 numel×bytes（= `nc*kh*kw*nb*elem`）。

---

## pd_op.conv2d_mmt4d_pack_weight

### profile

```
input  W    [oc, ic, kh, kw]     conv2d 权重（OIHW；grouped 时 ic 即 dim1 = IC/group）
output Wp   [g, nc, kc, nb, kb] 或 [g, nc, kc, kb, nb]（perm_inner）   mmt4d rhs 布局

ocg = oc/group, nc = ceil(ocg/nb), kc = ceil(kh*kw*ic/kb)
perm_inner（读自 op 的 perm_inner()）：inner tile [nb,kb] ↔ [kb,nb]
```

该 op 由 `PrepackHoist` 从常量 weight 的 conv 里 hoist 出来，放进 `pd_op.module_init` region，
**不属于任何 tile group**。它降成 `spine_init` 函数里的一次 `spe_conv2d_mmt4d_pack_weight` 调用，
在 `SpineTileCompilerInit` 阶段（dispatch 时）一次性 pack 全部 nc 段，forward 侧读的是已 pack 的 buffer。

### strategy

```
input W[oc, ic, kh, kw]
output Wp[g, nc, kc, nb, kb]（perm_inner 时 [g, nc, kc, kb, nb]）

spe_conv2d_mmt4d_pack_weight<nb, kb, perm_inner>(W, ic, kh, kw, oc, group,
                                                 nc_start = 0, nc_count = nc) -> Wp
```

- kernel 内部按 nb-block 循环：`nc in [nc_start, nc_start+nc_count)`，每 block pack 一个
  `[kc, nb, kb]`（或 transb 时的 `[kc, kb, nb]`）切片，`k_idx = kci*kb + ki` 越界时填 0。
- `perm_inner=true` 时 inner tile 从 `[nb,kb]` 转置成 `[kb,nb]`（供 `spe_mmt4d_transb` 读），
  仅 index 顺序翻转，`size = group*nc*kc*nb*kb*elem` 不变。
- **group**：packed 按 group 分块（group 步长 = 一个 group 的 `nc*kc*nb*kb`），`nc`/`kc` 都是
  每 group 分块数、`m` 尾零填充守卫用 `ocg` 而不是 `oc`。消费者（`LowerConv2dIm2colMmt4d`）
  因此按 `g*nc + (c % ocg)/nb` 选块 —— `nb ∤ ocg` 时这与 `c/nb` 不同。`group == 1` 时
  布局与分块退化回原式。
- init 侧：lowering 显式装配全部 10 个 runtime 参数（`W, Wp, ic, kh, kw, oc, group,
  nc_start=0, nc_count=nc, pad`）进 reads，`nb/kb/perm_inner` 保留为模板 attr；codegen 用统一的结构化渲染器，配合 host 的
  slot/alloc/weight 绑定在 `SpineTileCompilerInit` 里经 context 的 `alloc_with_id_fn` 分配，
  pack 写入局部 `constant_buffer[index]`，成功后发布 `runtime->constant_buffer`。

---

## pd_op.conv2d_direct_pack_weight

### profile

```
input  W    [oc, ic, kh, kw]     conv2d 权重（OIHW；grouped 时 ic 即 dim1 = IC/group）
output Wp   [g, nc, kc, kh, kw, nb, kb]      direct-conv rhs 布局

ocg = oc/group, nc = ceil(ocg/nb), kc = ceil(ic/kb)
```

### strategy

```
spe_conv2d_direct_pack_weight<nb, kb>(W, oc, ic, kh, kw, group,
                                      nc_start = 0, nc_count = nc) -> Wp
```

- Direct conv 把 kh/kw 留作独立滑窗维（规约轴 k = ic），所以 `kc` 索引**输入通道**，
  `[kh, kw]` 平面位于 `kc` 与 inner tile `[nb, kb]` 之间；inner 恒为 `[nb, kb]`（无 perm_inner）。
- **group** 与 `pd_op.conv2d_mmt4d_pack_weight` 同一契约：leading `g` 轴 + 每 group 的
  `nc`/`kc`，group 步长 = 一个 group 的 `nc*kc*kh*kw*nb*kb`，`m` 尾守卫用 `ocg`。
- init 侧同样是 10 个 runtime 参数（`W, Wp, oc, ic, kh, kw, group, nc_start=0, nc_count=nc, pad`），
  `nb/kb` 为模板 attr。

---

## pd_op.matmul_mmt4d_pack_weight

### profile

```
input  rhs   [k, n]  （transB=false）或 [n, k]（transB=true）     matmul 的 B 矩阵
output Wp    [nc, kc, nb, kb]     mmt4d rhs 布局

nc = ceil(n/nb), kc = ceil(k/kb)
```

与 conv pack 一样由 `PrepackHoist` 从常量 rhs 的 matmul 里 hoist 进 `pd_op.module_init`。
rhs 是 rank-2，直接复用通用 `spe_pack`（无需专用 weight-pack 模板）：`transB` 只决定把
rhs 的哪一维映射到 spe_pack 的 `[m,n]`，以及用哪组 perm 产出 `[nc,kc,nb,kb]`。

### strategy

```
input rhs[k,n] 或 [n,k]
output Wp[nc, kc, nb, kb]

// transB=false：rhs=[k,n]，m=k, n=n；m-block=kb、n-block=nb
spe_pack<.., kb, nb, perm_inner=true,  perm_outer=true >(rhs) -> [n//nb, k//kb, nb, kb] = [nc,kc,nb,kb]

// transB=true ：rhs=[n,k]，m=n, n=k；m-block=nb、n-block=kb
spe_pack<.., nb, kb, perm_inner=false, perm_outer=false>(rhs) -> [n//nb, k//kb, nb, kb] = [nc,kc,nb,kb]
```

- spe_pack 的模板 `mb/nb` 是输入 `[m,n]` 的第一/第二块维；`spe.mb`/`spe.kb` attr 分别承载
  这两个值，9 个 runtime 参数（ptr/offset/stride/size/pad）由 lowering 显式装配
  （与 forward 侧 conv A-pack 的 `spe_pack` 同一 IR 契约）。
- init 侧与 conv pack 同循环：`LowerTileOpForPirOp(sub_op, ...)` 按 op 类型分派到
  `WeightPackOp::LowerMatmulPackWeight`，产出带完整 runtime `reads` 的 `spe_pack` 调用；
  init 段用统一的结构化渲染器发射（与 forward 同一注册表）。

---

The shared frontend also defines `pd_op.pool1d_avg/max` and
`pd_op.pool3d_avg/max`, including ND shape inference, target block attributes
and the six-slot quantization schema. These local ranks execute only through
Default valid-tap dispatch. TileCompilerBackend claims local Pool only for
rank-four input; the strategies below intentionally remain2D. No ND SPE call
emission, halo or SPMD lowering is added by this frontend extension.

## pd_op.pool2d_avg / pd_op.pool2d_max（窗口池化）

Shared specialization always resolves rank and average/max kind, including
symbolic extents and ceil mode. These algorithm ops retain the original padding
policy; shared shape inference resolves SAME/VALID/EXPLICIT consistently with
native scheduling. This compiler lowering currently rejects `ceil_mode != 0`
before constructing a row-table call. Default's shared ND valid-tap fallback
executes floating/static INT8 ceil and non-square geometry without extending
the compiler kernel contract; the existing2D row-table fast path remains. Symbolic C
leaves the optional pad operand empty; no persistent dynamic-size pad is built.

`DecideInnerTilePool2d` and Default's row-table dispatch consult
`SupportsSpePool2dNcV2` for the complete window and epilogue. The decision
tries one vector first, then the fixed NB32 and NB64 exports. Floating
3×3 stride-two AveragePool is scalar-only with NB32 for FP32 and NB64 for
FP16. A missing row-table template still permits Default's ND fallback.
Tile validates the fixed instance before EmitC can name a scalar template.

### profile

```
input  X    [N, H, W, C]     （NHWC）
input  Pad  [c]              operand 1 预留给填充值，行表内核按有效性处理边界
output Y    [N, OH, OW, C]   （窗口池化，非 global）

kernel = {kh, kw}（读自 op 的 kernel_size()），strides = {sh, sw}，paddings = [pt, pl, pb, pr]
block = {mb, nb}（DecideInnerTilePool2d 产出）
```

与 dwconv 同一套 **direct row-table + v2 行表 ABI** 结构：kDdr 与 kTcmScratch 输入都在原
allocation 上直接构造行表，不产生 feature copy/temp，也没有 staging variant；FeatureSource
只校验 residency/topology 一致。计算走 `spe_pool2d_{avg,max}_nc`（行表 ABI，arity 12/11），
gather/write 坐标同样靠 stride 解耦。普通平均池化以 `NONE` 保留负均值。
历史 `MINMAXCLIP` 实例仅支持实域 ReLU，无法表示 `Clip[-1,2]`。
有界 Clip 保持为独立算子。量化平均使用同一行表，追加输入输出各自的 scale 和 zero point。

### strategy

```
input X[N, H, W, C]
output Y[N, OH, OW, C]

for n / h(h_tile) / wi(w_tile) / ci(nb):       # solved H/W macro steps
  ch_start = ci*nb; w_count = min(w_tile, ow_ext - wi*w_tile); c_count = min(nb, C_ext - ci*nb)
  h_base = h*h_tile; h_count = min(h_tile, oh_ext - h_base)
  input_rows / valid_w_begin / valid_w_end      # 同 dwconv 的 direct row table
  out_base = (n*OH_ext + h_base)*OW_ext*C + (wi*w_tile)*C + ch_start
  spe_pool2d_avg_nc<nb, kh, kw, sh, sw, dh, dw, epilogue>(
      input_rows, Y + out_base, input_row_count, valid_w_begin, valid_w_end,
      iw_stride, c_count, h_count, w_count, oh_stride, ow_stride, count_include_pad)
  # spe_pool2d_max_nc 同构，无 count_include_pad
```

H/W folding follows the shared window schedule declaration. The row table has
compile-time capacity for `h_tile`; the kernel receives tail-clipped runtime
H/W counts. Channel blocking stays at NB. Both compute and feature traffic
scale with the selected spatial steps, so fewer calls do not imply less work.
RVV max pooling selects its fast path per row and fully valid column interval;
one padding edge no longer sends the entire macro tile through edge handling.

- **avg 除数语义**（v2 才有 exclude-pad）：`count_include_pad==1` 时除数恒 `kh*kw`（padding tap
  计 0 但进除数）；`==0` 时除数是**本输出位置的有效 tap 数**（padding tap 既不进和也不进除数），
  零 tap 窗写 0。语义有效性与物理可读性分离——这是 v1 include-pad 假设之上的行为修正。
  The shared EP whitelist admits padded exclude-pad AveragePool. After graph
  import, backend validation restricts this case to Default; TileCompiler, MLIR
  and DefaultLegacy reject it during Compile. SAME_UPPER/SAME_LOWER follow the
  same backend restriction. The existing FP16 AveragePool kernel and schedule are unchanged.
- max 忽略无效 tap，浮点从负无穷开始，整数从类型最小值开始。

---

## pd_op.poolnd_global_avg / pd_op.poolnd_global_max（全局池化）

### profile

```
input  X    [N, H, W, C]     （NHWC）
output Y    [N, 1, 1, C]     （全局池化：H/W 规约到 1）

block = {nb}（DecideInnerTileNC 产出，仅通道分块，无 mb）
```

全局池化规约整个空间平面（`spatial = H*W`），逐通道输出。全局池化与 SE
共用 `MakePoolReduction`，分别按输入、输出类型计算字节步长。NHWC 走
`spekernel_ext::spe_reduce_nc<in, out, op>`（`ReduceMean`/`ReduceMax`），NCHW 走 `_cn` 尾轴版本。
量化平均按同一布局选择 `spe_reduce_quantize_{nc,cn}<int8_t, out, ReduceMean>`，在 `c, n` 之后传入四个编码标量。
H/W 是 reduce 轴（SPMD 里读完整 extent，从不 tile），通道轴按 `nb` 分块 + 可 SPMD-tile。

### strategy

```
input X[N, H, W, C]
output Y[N, 1, 1, C]

spatial = H * W
for n in [0, n_ext):
  for ci in [0, ceil(C_ext / nb)):
    ch_start = ci * nb                        # 通道元素索引（块起始）
    c_count  = min(nb, C_ext - ci*nb)         # 尾块
    ch_global = channel_origin + ch_start
    in_offset  = X.storage.ByteOffset({n_global, 0, 0, ch_global})
    out_offset = Y.storage.ByteOffset({n_global, 0, 0, ch_global})
    spekernel_ext::spe_reduce_nc<in, out, spe_reduce_op::ReduceMean>(
        X, in_offset, {X.stride_w*elem, elem}, Y, out_offset, {elem, elem},
        c=c_count, n=spatial) -> Y
    # max 使用相同 runtime 参数，模板参数改为 spe_reduce_op::ReduceMax
```

- NHWC 的 `in_stride[0]` 表示相邻空间位置的字节距离，`in_stride[1]` 为单个通道的元素宽度。
  NCHW 的 `in_stride[0]` 是输入通道间距，`in_stride[1]` 为单个空间元素的宽度。
- Avg 和 Max 的扩展核均无 epilogue。lowering 显式写 `spe.name_space=spekernel_ext` 和
  `spe.semantic`（`pd_op.mean` / `pd_op.max`），EmitC 据此生成 `spe_reduce_op` 模板实参。
- 规约轴（H/W）在 `spine_op_lowering_impl` 的 isolation view 里按 `out==1 && in>1` 标记为 `kReduce`，
  读完整 extent，SPMD 不 tile；`spatial = H*W` 从 reduce 轴的输入 extent 乘积读出。

---

## pd_op.se_module: prepared attention and tiled Multiply

`activation0` and `activation1` independently select `relu`, `swish`, or
`sigmoid` after FC1 and FC2. Missing attributes preserve the historical
`swish`/`sigmoid` defaults; malformed or unsupported attributes fail explicitly.
The frontend accepts either GlobalAveragePool or an equivalent spatial-only
NHWC keepdims ReduceMean, so a ReLU/Sigmoid SE uses the same prepared algorithm.
See [frontend canonicalization](frontend_canonicalization.md#se-spatial-mean-and-activations)
for the admission checks. Swish remains alpha=1 with float precision mode 0;
ReLU and Sigmoid use null unary configs. Both in-place activations preserve
the FC compute dtype, byte strides, and existing preparation buffer budget.

SE requires its full NHWC feature at the group boundary. Clustering cuts incoming
fusion at `RequiresBoundaryFeatureInput`; all preparation operands must be available
at worker entry, including runtime biases and encoding parameters. The final
Multiply remains spatial/channel tiled and may fuse with downstream window ops.

`BucketLower` supplies `TileLoweringContext::worker_prepare` and `worker_batches`.
`LowerSEModule` emits GAP, MV, Activation0, MV, Activation1 into the worker preparation
segment, ahead of `tile_inner`. Idle workers skip this computation. Each active
worker computes attention once for each batch it owns, independently of its inner
tile count. Preparation runs on every invocation; feature-dependent attention is
never an initializer or a cache shared between workers.

The two FC weights use plain `[m,k,1,1]` storage or a shared init pack.
FP16 uses NB=32/KB=8: an IME2/VLEN1024 target chooses `perm_inner=false`, stored as
`[1,ceil(m/32),ceil(k/8),32,8]`; other targets choose `perm_inner=true`, stored as
`[1,ceil(m/32),ceil(k/8),8,32]`. FP32 uses RVV NB=16/KB=8 with `perm_inner=true`,
stored as `[1,ceil(m/16),ceil(k/8),8,16]`. `DecideSEWeightTile` verifies
the two activation instances, GAP and the Multiply gate, including the
quantization step on INT8. Both FCs use one layout with matching pack and
MV instances. The prepared layout survives scalar fallback. If the packed
pair is unavailable, a supported row-major MV can consume plain weights.
Lowering validates dtype, group=1, both logical block counts and the full inner
layout, then passes `spe.nb`, `spe.kb` and `spe.perm_inner` to both MV calls.
Inconsistent layouts fail before code generation.

`BuildWorkerBatchRange` derives the batch interval from the first and last valid
worker tile IDs. NHWC batch is the slowest tile axis, so the interval is contiguous.
Static attention capacity is the maximum covered batch count B across workers,
not the whole model batch count. An untiled batch axis covers all N batches.

Floating SE keeps `[B,C]` attention in the output dtype. GAP uses `[C]` workspace,
FC1/Activation0 use `[c0]`, and FC2/Activation1 write the persistent attention row directly.
FC weights and biases stream from their existing DDR operands. GAP uses
`spekernel_ext::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean>` with `c=C`, `n=H*W` and input byte
strides `{X.stride_w*elem, elem}`.

Multiply derives logical points from the output iteration interval, maps the
feature with its gate access, and uses each view's `ByteOffset` independently. Its attention byte offset is
`((global_batch - worker_batch_begin)*C + global_channel)*elem`; its channel length
is the actual output window extent. Existing halo clipping remains unchanged.

`SEModuleTempBufferInterface::GetWorkerPreparation` reports persistent attention,
prepare-only activation workspace, and setup traffic/compute. The unified scratch
model keeps attention through the final inner iteration and allows downstream
compute to reuse the preparation workspace. Only Multiply contributes per-tile
work; GAP/FC work is charged per owned batch, without multiplying it by k.

### Integer SE precision promotion

The shared frontend selects complete INT8 SE boundaries and promotes the internal
GAP/FC/activation path to FP16. It deliberately omits matching internal activation
QDQ; parameter DQ is evaluated rather than discarded. Observable internal values
retain their source chains. Default uses the same kernels directly through its
ComputeDispatch, while TileCompiler emits the preparation and tiled gating below.

For `precision="int8"`, the eleven operands are
`F, W0, B0, W1, B1, Fs, Fz, GateS, GateZ, Os, Oz`. Stage-2 has already
dequantized both weights into owned fp16 initializer payloads and packed them
in the existing 32x8 MV layout. The feature and result remain i8, and the
three scale/zero-point pairs remain ordinary SSA dependencies.

The internal sequence is:

```text
module_init: cast constant B0/B1 from real-domain f32 to fp16
worker_prepare, for each owned batch:
    GAP(i8 feature, Fs, Fz) -> fp16[C]
    MV(fp16 vector, fp16 packed W0, fp16 B0) -> fp16[c0]
    Activation0 -> fp16[c0]
    MV(fp16 vector, fp16 packed W1, fp16 B1) -> fp16[C]
    Activation1 -> fp16[C]
    Quantize(GateS, GateZ) -> persistent i8[B,C] row
for each inner tile / batch / output pixel:
    quantized Multiply(gate row, feature, GateS/GateZ, Fs/Fz, Os/Oz) -> i8
```

The fp16 `spe_mv<T,nb,kb,epilogue_type,perm_inner>` ABI reads bias as `T`. Specialization inserts fp16
`pd_op.cast` operands for both QDQ SE biases; constant preparation hoists them
into `module_init` alongside the packed weights. Forward consumes the prepared
operands directly, with no bias scratch or runtime cast. MV accumulates in f32
and stores fp16; both selected activations also store fp16. Internal QDQ operations
inside the matched SE are intentionally not replayed.

GAP reduces rows through `spekernel_ext::spe_reduce_quantize_nc<int8_t, _spe_fp16_, spe_reduce_op::ReduceMean>`.
The four encoding arguments are the feature scale, feature zero point, `1.f`
and `0`. Both unary activations use
`spekernel_ext::spe_unary_2d`; prepared gate Q uses
`spe_quantize_2d<_spe_fp16_,int8_t>` with f32 scale, followed by
`spe_binary_2d_quantize` Multiply. These ext kernels preserve the corresponding
public scalar/RVV arithmetic. Shared 2D normalization folds affine spatial
rows and keeps batch-dependent attention outside any mixed broadcast fold.
Per-worker preparation uses `2*(C+c0)` workspace bytes and `B*C`
persistent gate bytes. The fp16 workspace is reusable after preparation; the
i8 gate remains live through the inner loop. Tile coordinate mapping and tail clipping are unchanged.

---

## pd_op.col_scale

The three f32 operands are input scale, weight scale and output scale. Input
and output encodings are scalar; weight scale is scalar or `[channels]`.
The `channels` attribute determines the f32 result shape. Lower emits
`spekernel_ext::spe_col_scale<float,float>` with positioned input/output pointers,
logical channel count and weight-scale element count. The kernel computes
`(in_scale * weight_scale[c]) / out_scale` and performs scalar broadcast.
Bias preparation reuses it as `col_scale(1.0f, bias, out_scale)`; the middle
operand may be signed or zero, while encoding scales remain positive.

Constant preparation hoists the complete op to init when all operands are
constant. Otherwise it remains an atomic, untiled forward op, reads the complete
input scales and writes the complete channel vector without scratch. Conv and
matmul keep their existing epilogue preparation and channel-tail handling.

## pd_op 元素一元族（tanh / sigmoid / relu / exp / clip / swish / hard_sigmoid / hard_swish）

### profile

```
input  A    [s0, ..., s_{r-1}]    rank r >= 1
output Y    [s0, ..., s_{r-1}]    （同 shape）

semantic → spe_unary_op 枚举：
  tanh→Tanh, sigmoid→Sigmoid, relu→Relu, exp→Exp, neg→Neg, softplus→Softplus
  clip：非编码形式（含 FP16 / FP32 / FP64 / 整数）统一走 `spe_clip_2d<T>`；编码 INT8 走 `spe_unary_2d_quantize<..., Clip>`
  swish→Swish（固定 alpha=1）
  hard_sigmoid→HardSigmoid（参数化，带 slope/offset）
  hard_swish→HardSwish（固定 alpha=1/6, beta=0.5）
```

`MakePointwise2DLoopNest` first selects the largest physically contiguous
suffix shared by the output and every mapped feature. It then folds adjacent
outer axes into rows only when every operand has one affine positive pitch or
broadcasts over that whole row range. Each input independently broadcasts its
row and column dimension. A mixed mapped/repeated row range stops folding.

### strategy

```text
rectangle = MakePointwise2DLoopNest(output, feature_accesses)
for each remaining bounded outer ordinal:
    VerifyPointwiseAccess(invocation, slot, access_id, rectangle.covered_block,
                          rectangle.inputs[slot].required_guard)
    spe_unary_2d(in, in_offset_bytes, in_row_pitch_bytes,
                 out, out_offset_bytes, out_row_pitch_bytes, rows, cols, config)
```

The anchor block supplies addresses only. `covered_block` retains ALL folded
axis extents, and each `RequiredInputRegion` plus output storage/defined region
is checked by the frozen invocation proof. Column and outer-loop boundaries
remain separate. Unknown affine equalities stop folding; an innermost physical
stride greater than one becomes `[active_columns,1]`, with that stride as row
pitch. Empty rectangles emit no call. Semantic broadcasting comes from access
mappings and never from a one-element tile tail. All offsets/pitches are
converted from elements to each operand's own byte width at call assembly.

Clip configuration carries explicit scalar minimum/maximum IR expressions.
Runtime tensor bounds use `Load` at their own view's element offset; PIR Full
literal bounds use the typed scalar attribute, and absent bounds use infinity.
Codegen renders those values directly without appending a hidden `[0]`.

- 量化 site 的实现选择写在 `spe_unary_config.precision_mode`（见上文与
  [spe_kernel.md](spe_kernel.md#spe_unary)）；浮点 site 保持 0。
- `hard_sigmoid`：将 PIR `slope/offset` 写入 `parameters.HardSigmoid.alpha/beta`。
- `hard_swish`：显式写入固定 `parameters.HardSigmoid={1/6, 0.5}`；该 kernel 与 HardSigmoid 复用参数槽。
- Floating unary operations use ext 2D instances. RSqrt evaluates FP32 square root and reciprocal instead of the public legacy seven-bit estimate; see [RSqrt accuracy](../okf-helper/references/pointwise_2d.md#rsqrt-accuracy). Other instances retain their documented arithmetic; the historical ext precise Sigmoid/Swish family is not selected.
- 两个 Hard op 都显式注册 `IdentitySpmdParallelInterface`：输出 tile 一对一映射到唯一输入，且与
  `axis_role_analysis` 的 unary role 继承保持同一规则。

---

## pd_op.cast（一元 dtype 转换）

Cast uses `MakePointwise2DLoopNest` and
`spekernel_ext::spe_cast_2d<in_type,out_type>` with independent byte row
pitches, rows and columns (8 reads). The same lowering handles constant
`module_init` preparation. It introduces neither packing nor scratch storage.

### Explicit Quantize/Dequantize boundaries

Only per-tensor scalar (`[]` or `[1]`) and matching one-dimensional per-axis
encodings are supported. The backend rejects nonzero `block_size`, mismatched
scale/zero-point shapes and invalid quantization axes before partitioning;
the importer and direct boundary lower also reject blocked quantization.

Explicit per-tensor `pd_op.quantize_linear` and `pd_op.dequantize_linear`
use `spe_quantize_2d<I,O>` / `spe_dequantize_2d<I,O>` (10 reads). The first eight
reads are input/output pointer, byte offset and row pitch, rows and columns;
the last two are the integer side's f32 scale and i32 zero point value. Q uses
f32/f16 input and i8 output; DQ uses i8 or constant i32 input and f32 output.
A required f16 result retains the existing DQ-f32 followed by Cast preparation.
Per-tensor classification requires the explicit quantization kind and count=1.

For a static per-axis encoding, the legacy public Q/DQ boundary ABI remains;
the quantization axis stays outside the contiguous vector segment. Each iteration loads the scale and zero point using the
axis's global coordinate; if it is the innermost axis, each call has size one.
The QDQ SPMD interface reads the full parameter vectors and derives output
shape from data only, preventing a channel encoding from becoming an unrelated
trailing-axis broadcast. `axis` and registered-builder `quant_axis`, including
negative axes, follow the same rule.

`pd_op.requantize_linear` is the fused form of a real
DQ -> Q pair: five operands (integer tensor, in scale, in zero point, out scale,
out zero point) and no attributes. It emits one
`spekernel_ext::spe_requantize_2d<int8_t,int8_t>` call per foldable row block.
The 12 reads are `in, in_byte_offset, in_byte_pitch, out, out_byte_offset,
out_byte_pitch, rows, cols, in_scale, in_zp, out_scale, out_zp`.
The established `FoldPointwiseRows` partition is retained: rows/cols match the
old n/c, including the RVV four-row arithmetic boundary. It is not flattened.
`PointwiseCoveredBlock` restores the entire folded region for verification;
the same full-region rule applies to `CopyRegion`. See
[spe_kernel.md](spe_kernel.md#pointwise-2d) for the new ABI and preserved math.

Reshape, Flatten, Squeeze and Unsqueeze retain their existing zero-copy view
lowering for i8 storage. They have no quantization-specific attributes or
parameter slots.

---

## pd_op 元素二元族（add / subtract / multiply / divide / pow / prelu）

### profile

```
input  A, B  [s0, ..., s_{r-1}]    （可 broadcast，输入维 == 1 → index 0）
output Y     [s0, ..., s_{r-1}]

semantic → spe_binary_op 枚举：add→ADD, subtract→SUB, multiply→MUL, divide→DIV, pow→POW, prelu→PReLU
```

`PRelu` admits matching FP32/FP16 data, slope and output, with positive static
data shapes of rank one through four. The slope broadcasts to the data shape;
it cannot expand that shape. Ordered operands are data first, slope second:
`y = x > 0 ? x : x * slope`. Axis-role analysis, SPMD mapping and temporary
storage budgeting use the existing broadcast binary rules. PRelu retains its
two floating operands and explicit Q/DQ boundaries; the compiler does not fuse
its quantization encodings. The library independently provides scalar/RVV int8
PReLU through `spe_binary_2d_quantize`.

For `precision="int8"`, binary lowering preserves both input encodings and the
output encoding, and emits `spekernel_ext::spe_binary_2d_quantize` with all six
scalar parameters. Swish/HardSwish similarly emit `spe_unary_2d_quantize` with
their four boundary parameters and existing unary configuration. Swish uses
alpha=1; HardSwish uses alpha=1/6 and beta=0.5. Every **quantized** unary site
also asks for the library's table form (`precision_mode = 1`): the library
builds a 256-entry table by evaluating the operator's own per-element polynomial
once per int8 code and then gathers, so an i8 -> i8 site gets bit-identical
output for roughly a seventh of the inner-loop instructions. A floating-point
site must keep `0`, where the same flag selects between two different
approximations rather than a cheaper equal one; see
[spe_kernel.md](spe_kernel.md#spe_unary) for the field's per-operator meaning. Encoding parameters do not
participate in vector folding. Data broadcasting, halo reads, physical byte
offsets and scalar-side size-one handling reuse the floating-point traversal.
The float branch uses `spe_binary_2d`/`spe_unary_2d`. Each architecture retains
its previous arithmetic and rounding path; this migration does not replace
quantized binary arithmetic with the independent requantize formula.

### strategy

Binary lowering uses the shared 2D normalization with original operand order.
The 13 reads carry three pointer/offset/pitch triples followed by lhs rows/cols
and rhs rows/cols. The quantized form appends six encoding values (19 reads).
`Binary2DCall::Encode` and `Decode` use the same namespace-aware `KernelAbi`
lookup and require the binary 2D family. Ordinary, logical and bitwise calls
use 13 reads. The quantized unary ABI also has 13 reads and belongs to a
different family. Both writes must match the output tensor and byte offset
in the third triple.
Both row and column broadcasts are runtime shapes; there is no vector_scalar
attribute or template argument. Repeated sub-vectors stop only the fold that
would mix broadcast and mapped non-singleton axes.

Floating Clip accepts omitted trailing bounds and explicit empty operand slots. Bound
scalar loads use their original slot and logical scalar storage; absent bounds
use infinities emitted with standard C++ `numeric_limits`, including Init-fed
scalar parameters. Encoded Clip instead has five operands
`(data, input_scale, input_zp, output_scale, output_zp)` and real `min`/`max`
attributes. Its kernel config reads the attributes, never encoding slots as
bounds. See [Clip QDQ representation](qdq_representation.md#clip-quantization).

Physical linearity and semantic availability are separate checks. Exact stride
equalities establish coalescing, while the binder's complete access proof and
`VerifyPointwiseAccess` establish that the bounded span is readable and its
output is defined. A missing producer region is an error rather than an input
coordinate clamp. An inactive tail emits no call.

**mmt4d 族 epilogue 的 bias 读跨度（kernel ABI 契约）**：`spe_mmt4d[_transb]` 的 epilogue 按 `nb` 读 bias（每 n-block 恒 `nb` 个，输出写才按 `valid_n` 钳制），调用方必须保证 bias 可读到 `ceil(N/nb)·nb` 个元素。`N % nb != 0`（resnet 的 1000/1001 类 FC 头）时：**prepared bias 由 group_prepare 段直接按补齐布局驻留**（prepared 缓冲的 resident 尺寸即 `[ceil(N/nb)·nb]`，拷贝仍只搬真实 N 个值，补齐区是可读垃圾——与 bias_pad 同一契约），tile 内无任何补齐拷贝；仅 per-block 形态才把 bias 每条带暂存进补齐 temp（`spe_memcpy` 每条带一次，`bias_pad`）。`mm_bias_pad`（matmul，无 prepare 分支）保持每条带暂存。补齐区的值只进 `valid_n` 之外的死列，永不写出。**grouped conv 的 `N` 是 `ocg`**：它的 epilogue 只读本 group 的 bias 切片（`n_start` 为 group 内局部坐标），所以补齐长度按 `ocg` 算、源指针加 `g*ocg`；按 `OC` 判会漏掉这份 staging（见 §grouped conv）。

**块 count 的双重钳制**：mmt4d 的输出块同时受 `TileOutput.iteration_region`
和完整逻辑输出域约束。`MakeOutputAxisBlock` 从非负 ordinal 得到逻辑起点与实际 count，
通道尾块再按完整逻辑 C/N 限制有效写入。地址通过输出 storage 的 origin/stride 转换；
prepared bias 的物理补齐容量只服务 kernel 读取，不扩大合法输出域。

## Storage copies and transform views

`LowerStorageCopy(source, destination, ctx)` is the explicit same-shape copy
entry for bufferization plans. The driver proves `VerifyStorageCopyCoverage`
immediately before calling it. Both endpoints retain their own origin, strides
and bound Slice base. A fully contiguous region uses `spe_memcpy`; otherwise
`CopyRegion` forms contiguous columns and combines compatible rows into
`spe_memcpy2d` with two independent byte strides. A strided last axis can be
copied as one column with multiple rows, preserving the kernel's stride ABI.

Permute maps output logical points with the registered axis bijection. Its
canonical matrix axes come from the single-axis move, and all remaining axes
retain independent worker-local ordinals. For a one-byte move to or from the last axis,
`PermuteBlockSpecForTarget` uses the selected output kit's explicit artifact
inventory together with the target architecture, and the shared
schedule declarer chooses direct or three-buffer TCM staging from the actual
post-residency headroom and a fixed logical operator family. The shared
`PermuteStagingAdmissible` declines staging for non-rank-four operators while
retaining the existing direct path for legal moves. Direct execution still
requires the existing contiguous matrix inner axes; this is not new arbitrary
stride support. The rank-four policy uses the full operator shape and at most one common
logical prefix, without assuming storage pitch. Full N and full M opportunity
must reach the registered block edges. The family does not change when a tile
candidate shrinks H/N; insufficient headroom may still require direct fallback.
Actual worker rectangles may use RVV tails. This policy cannot replace the
storage coalescing proof or overwrite nominal access accounting.
The stamped original axes bypass family selection and pin that choice: staged
has both `m_block` and `n_block`; direct has neither. Each block uses existing
memcpy2d, permute and memcpy2d calls with independent source/destination pitches.

After validating the original decision, lowering may coalesce one adjacent
matrix-M prefix into a rank-preserving `[H,W] -> [1,H*W]` frame. It requires
full active W and both actual stride equations, plus complete invocation
rectangle coverage. All axis names and fixed steps remain in `ApplyLoopSchedule`;
only emission extents and addresses change. Singleton M, unknown, partial or
pitched row relations retain the uncoalesced staged frame. No worker ownership, frontend
capability or kernel ABI changes. Existing non-staged rank-four true-2D moves
and other element widths retain the direct path. Split and flatten
perform no data movement: each result already has its own bound logical view.
Atomic concat keeps its full-input descriptor; materialized sections refine
that proven envelope with the explicit section offset checked against the
bufferization plan. Pack/ColScale/ColSum consume their full logical inputs,
validate the dense layout required by their pointer ABI, and use each bound
view's own logical base. Matmul pack retains its supported input strides.

## pd_op.split / pd_op.concat（沿轴切分 / 拼接）

### profile

```
split : x [s0, ..., s_{r-1}] --axis--> out_i [s0, ..., s_axis/n, ..., s_{r-1}]  (i = 0..N-1, 多输出)
concat: in_i [s0, ..., s_axis_i, ...] (i = 0..N-1) --axis--> out [s0, ..., Σ s_axis_i, ...]  (单输出)
```

- `split` 是 spine 路径**第一个多输出 op**：一个输入沿 `axis` 切成 `N` 个 section（`N = num_results`）。
  section 大小**逐 result 从 `op->result(i)` 的类型读**，不依赖 `sections` 属性——均分、不均分都成立。
- `concat` 是单输出：`N` 个输入沿 `axis` 拼成一个输出，是 split 的逆操作。
- `split` 保持**原子（atomic）数据搬移 op**：`ForbiddenMergeSpmdParallelInterface`，独占一个 group，
  单 worker 读全量输入、写全量输出（与 transpose/reshape/flatten 同类）。
- `concat` standalone 执行保持 atomic，保留完整输入窗口和原 DDR alias/copy 行为，包括已证明互斥的多 worker
  静态复制。内部单结果 concat 可加入多算子 group：只有输出不逃逸且访问几何、所有权和 TCM 预算均通过时，
  才将输入 section 显式复制到组内 TCM 结果供组内消费者读取。否则保留原 DDR concat 路径。组内 concat 是真实
  reader/writer，必须参与访问覆盖和同步规划。
- `axis` 属性 importer 存为 `Int64`（`ReadAxisAttr` 兼容 Int32/Int64，负轴 `NormalizeAxis` 归一到 `[0, rank)`）。

### strategy（BufferView 与必要复制）

`spe::AcceptsSectionStorage` 保留 PIR op、operand/result slot、dtype、shape 和元素
stride 查询接口，默认允许，仅排除输入 slot 0 不满足连续后缀的 Softmax/log_softmax
（含规范化 axis）和 YoloDecode（从 axis 1 起，布局无关的「除 batch 外全密」，
NCW 与 NWC 都满足）。singleton stride 不影响逻辑连续性，
前缀 padding 不受该策略限制；其他端口和输出仍通过。
它不证明 kernel 的任意 stride 能力，也不批准 input/output alias。bufferization
另行检查完整 section 覆盖、全部 DDR 读写不冲突及事务发布；各 lowering 保留自身
存储约束，不依赖此入口补充验证。详见
[分段存储族规则](bufferization.md#split--slice-分段存储族重定向)。

存储关系在 `RunGroupCluster` 后由 `RunSpineBufferization` 冻结，详见
[Group 间 Bufferization](bufferization.md)。`SpineGroupLoweringDriver::Run(program, buffers)`
读取规划，不再执行 concat alias 预遍历或在 GetTensor 中推导分段布局。

```text
split:
  section.buffer_id = source.buffer_id
  section.strides = source.strides
  section.offset_bytes = source.offset_bytes + prefix * source.strides[axis] * elem_bytes

concat:
  destination_section = section_view(concat_output, axis, prefix)
  eligible_producer.output_view = destination_section
  otherwise: CopyAction(source_view, destination_section)
```


Ordinary pointwise concat producers use the lowering-owned
`SupportsStridedPointwiseOutput` capability. Unary/binary and cast lowering,
including per-tensor Q/DQ, may write any static positive-rank row-major pitched
view with a contiguous innermost axis. The check uses the actual inner address
span (including row gaps), rejects overlap and arithmetic overflow, and is
independent of axis roles. Per-axis Q/DQ retains the previous layout path.
Consumer layout checks, external/shared ownership, complete invocation coverage,
and allocation/lifetime verification still apply. This output capability does
not add frontend rank support or extend Split/Slice family reconstruction or
reshape inversion.

For several dequantizations followed by a concat along the decoder's position
axis, each dequantization can inherit the concat destination's layout and its
section offset, so bufferization emits no concat copy action and allocation
starts the common root lifetime at the earliest redirected writer. The section
is a row range in the position-major (NWC) layout the operator now prefers and a
column range of every row in the channel-major (NCW) one: the first redirects on
the concat's own strides and a leading row offset, the second additionally on the
row pitch, which is why only the channel-major form needs the pitched-writer
capability. Each branch's scale, zero point and logical extent stay independent
of the shared physical layout either way.

- **split 读侧**：直接从 source 的实际 stride 派生 section；source 可以是调用方输入。
  section 保持独立 Tensor/ViewId，运行时绑定 `buffer_base + offset_bytes`，兼容描述符
  `elem_offset = 0`。固定在其他外部输出的 section 使用必要复制，不强行合并端口。
- **concat 写侧**：从最终目标建立分段，合法内部 producer 直接写入；自身也是 graph output
  的输入保留独立调用方绑定，该段必须复制。已经共享连续分段存储的输入可以重建整体视图。
- **调用方端口适配（前端）**：graph input 属于调用方、graph output 必须落在绑定地址，二者都不可
  重定向。前端 `ExternalPortCopyPass` 在这些边上插入 `pd_op.copy`，于是视图 op 只看到内部 producer
  或只写出内部 section：concat/split 组保持零拷贝空体（不发射整组执行外壳），搬移
  变成普通可切分 copy，而不是原子组内 `full_window` 复制（默认 `if (tile_id == 0)`，其余 worker
  空转；满足条件的连续/二维跨步拷贝按元素/行切给全部 worker，见 bufferization/strategy 的复制一节）。
  字节数不变。**只适配直接端口**：`input -> split -> section -> concat` 这类隔一层视图的边不做
  数据流追溯，仍由 bufferization 物化。
- **布局**：BSSC 要求 `HStride == W * WStride`，允许 pixel/channel gap 与 batch gap。
  kernel、pack、prepare 读取描述符中的实际 pitch；布局无法证明兼容时保留物化。
- **复制**：`SpineCopyAction` 的源/目标 shape、dtype 相同，统一使用 `LowerStorageCopy`。
  每段分别读取源和目标的 stride，不将第一段的 pitch 套到其他段。非连续 reshape 也通过
  规划的同 shape 写视图走这一路径。
- **atomic 完整复制的两种形态**：完整窗口（`full_window`）的复制默认只由 tile 0 执行一次
  （`if (tile_id == 0)`，其余 worker 空转）。但当 owning op 的 body 为空（`LowersToEmptyBody`：
  reshape/flatten/squeeze/unsqueeze/split/concat/slice）且该复制 lower 成**单条静态长度的连续拷贝**
  或**单条静态行数的二维跨步拷贝**时，分别按连续元素段或行段分给全部 worker
  （`CopyWorkerPartition` / `LowerWorkerPartitionedStorageCopy`）。连续复制的两端指针按元素偏移，
  `spe_memcpy` 的长度及写效果偏移按字节计；二维复制保留两端各自的字节 pitch，以整行为单位分区。
  各段互斥、每字节只写一次，执行规划在后续存储冲突前插入 barrier 定序。
  这些语句必须发在 tile guard **之外**——atomic 组只拥有一个 tile，guard 只会放行该 tile 的 worker。
  仅当本 op 的全部复制源与全部复制目标的存储字节区间无交集时允许分区；存在依赖链时整组回退，
  保持原顺序。折行后必须无外围循环，长度及访问守卫可静态证明；无法证明时保留 tile 0 复制。
  零元素/零行 worker 在整个调用前跳过，连同指针参数一起受守卫控制。
  对连续复制 `units = elements`，二维复制 `units = rows`：
  `chunk = units / workers + (units % workers != 0)`，
  `begin = min(worker * chunk, units)`，`count = min(chunk, units - begin)`。
  最大 worker 的乘积必须能以 int64 表示，否则保留 tile 0 复制。二维行分段与
  `SpineConcatImpl` 的 `ParallelScheduleForRange` 一致；每个 worker 按输入顺序发射拷贝。
- **body 是否为空**：view/split/concat 都可能具有复制动作。按名称的 `LowersToEmptyBody`
  必须结合 `HasCopies`；最终分类由 `AnalyzeSpineGroupEffects` 递归分析实际函数体，
  包括控制条件、Let、循环边界及嵌套 Load/Call。无法证明纯元数据的节点按有执行效果处理。
  空组不进入执行计划，composer 不复制它的 guard/loop、profile 或 dump 外壳；
  必要的调用方绑定、初始化视图和模块公开入口仍保留。物化 group 的读写参与统一同步规划。

- **窗口类算子的通道轴窗口规则**：conv/dwconv/pool/eltwise 的循环界和有效 count
  取各自 `TileOutput.iteration_region`，并受完整逻辑域约束。全局通道坐标用于选择
  权重、bias 和量化参数；输入、输出地址分别使用各自 storage 的 origin 与 stride。
  物理容量保持冻结的 nominal/halo 分配尺寸，非分片轴保持该 tensor 自身的完整逻辑
  长度。异构组不会复制主输出的通道数，pointwise 尾轴折叠另行证明连续性。

### 多输出 lowering 约定

- `SpineLoweredOp` 携带 `outputs` vector（`LowerOps` 遍历 `op->num_results()`，`write_tensor_names`
  覆盖每个 section）；`spe::LowerOpMulti` 分派 split/concat 后转发单输出 op 到 `spe::LowerOp`。
- 单输出假设的三处放宽：`BuildOperationTilePlan` / `spmd_temp_buffer_analysis` 用 `result(0)` 作为
  tile plan 的代表输出（原子 op 恒 grid 1、永不 tile）；`HasCompatibleTileOwnership` 因 ForbiddenMerge
  不会对 split 触发。
- 轴角色：split/concat 的 section 不改变轴的语义角色（channel split 仍产出 channel section），
  `RunAxisRoleAnalysis` 里二者都返回 source operand 的角色（`UnaryRoles`）。

### 视图标识约定

- PIR Value 显式映射 ViewId，Tensor/Buffer 兼容描述符的稳定名称解析回 ViewId。
  EmitC slot 按 ViewId 去重；底层 BufferId 决定分配和绑定。缺失绑定直接报错。
- extract 的结果复用完整 source 的 ViewId，动态窗口仍来自 extract 属性；insert 的
  compute result 通过 destination/yield 连线关联完整输出，不能依赖 insert 遍历次序。
- `buffer->strides` 保存 int64 元素 stride 常量；字节偏移保存在 BufferView，运行时只应用一次。

---

## pd_op.module_init（region op）

### profile

```
region contains the constant preparation DAG (pack/copy/cast/fill and Stage-2 QDQ arithmetic)
result[i]  ← cf.yield 的第 i 个 operand（类型取自 yield operand）
```

`ModuleInitOp` 本身不产出 tile 计算，它把常量权重 pack 从 forward 流程里剥离出来。
lowering 驱动（`SpineGroupLoweringDriver::Run`）在降完所有 `parallel_dispatch` group 后，
遍历 program 找 `pd_op.module_init`，把 region 里的 pack op 经同一个 TileOp 分派
（`Conv2dMmt4dPackWeightOp → WeightPackOp`）降成独立的 **`spine_init`** `LoweredFunc`，
与 forward 的 `spine_region` 函数一起放进 `ir::Module`。

### strategy

```
// 无 tile loop，dispatch 时一次性执行的直通 prologue
for each sub_op in module_init.body():        # 跳过 cf.yield
  if sub_op is conv2d_mmt4d_pack_weight:
    emit spe_conv2d_mmt4d_pack_weight<nb, kb>(...)  # 见该 op 的 strategy
```

- Init 的 Tensor/ViewId 和持久 Buffer 容量由 bufferization 提供；lowering 保留预处理 DAG 的
  调用顺序。codegen 通过显式绑定及调用的 tensor reads/writes 解析 `weights[]` 和持久结果，
  不依靠参数相邻关系推导存储。
- codegen 按名识别 `spine_init`，用与 forward 相同的结构化渲染器（注册表 + 显式 reads）把它的
  `ir::Call` 翻译进 `SpineTileCompilerInit`；tensor 绑定到 `weights[]`/`constant_buffer[index]`。
  常量指针由统一 arena 的规划偏移派生，不逐 Pack 分配；Init 按当前执行机器的架构和
  artifact inventory 选 host namespace（x86 scalar，rv64 使用 HostArch 去掉 IME），
  复用已经按 device target 确定的 packing block、stride 和 arena 布局。

---

## pd_op.parallel_dispatch / extract_tensor / insert_tensor（group 边界与视图）

这三个是 **group 结构化 op**，不是计算 op，不产出 spine-kernel 调用：

| pd_op | 角色 | lowering 侧处理 |
|---|---|---|
| `pd_op.parallel_dispatch` | group 边界：region body 是一个 group 的计算，block args = `iter` + 每 result 一个全量输出 buffer | 驱动遍历它，读 `parallel_tile_sizes`/`num_threads` attr 作为 tile 决策与 grid 的唯一来源 |
| `pd_op.extract_tensor` | 输入 halo 视图：`source`(全量 DDR 输入) → 带 `{sizes, origin}` 的 subview | bufferization 映射到完整 source 的 ViewId；lowering 从 attr 读取 halo 窗口 |
| `pd_op.insert_tensor` | 输出写回：`dest`(全量 block arg) ← `value`(compute subview) | bufferization 根据 dest/yield 连线映射完整输出 ViewId，lowering/composer 使用稳定描述符 |

---

## pd_op.matmul_mmt4d_pack_weight（走 spe_pack，已接）

`matmul_mmt4d_pack_weight` **已有** spine 路径，与 conv pack 共用 `kWeightPack`，但产出的
kernel 是通用 `spe_pack`（rhs 是 rank-2，无需专用 weight-pack 模板）。详见上文该 op 专节
（「pd_op.conv2d_mmt4d_pack_weight」同级的 matmul 小节）与 spe_kernel.md「spe_pack」。

- 分派：`MatmulMmt4dPackWeightOp → kWeightPack`（`tile_op_strategy.cc`）。
- lowering：`WeightPackOp::LowerMatmulPackWeight`，按 `transB` 选 perm 组合：
  - `transB=false`（rhs `[k,n]`）：`spe_pack<.., kb, nb, true, true>` → `[nc,kc,nb,kb]`
  - `transB=true`（rhs `[n,k]`）：`spe_pack<.., nb, kb, false, false>` → `[nc,kc,nb,kb]`
- init：`pd_op.module_init` 的 init lowering 与 conv pack 同循环，`LowerTileOpForPirOp(sub_op, ...)`
  按 op 类型自动分派；init 段用统一的结构化渲染器发射，func_name（`spe_pack` /
  `spe_conv2d_mmt4d_pack_weight`）由 lowering 的 `spe.func_name` 决定。

## pd_op.matmul_mmt4d_constant

Floating column bias uses `ADD_BIAS_MINMAXCLIP` with absent clip operands
(neutral bounds), rather than a bias-only mask. This is the common K1/K3
artifact contract consumed by both TileCompiler and Default; it preserves
negative outputs and does not imply a ReLU.

INT8 constant MatMul supports either signed-byte REQUANT output or FP16/FP32
DEQUANT output. The latter retains `precision=int8`, real FP32 bias/scale,
INT32 input-zero-point column correction, and a null output zero point. Input
pack/weight strides and scratch use INT8 element size; output byte strides and
storage follow the result dtype. DEQUANT and ordinary REQUANT use existing
`m16n32k16` kernels on K3. Scale-safe constant-RHS REQUANT selects the existing
`m32n32k16` HP kernel with mask 224. Its FP16 bias/scale are produced by
`colsum_colscale_hp`, including a zero bias vector when the original bias is
absent; correction and output zero point are folded into the bias. Lowering
forwards the specialized quantized epilogue mask and uses actual parameter dtype
widths for bias/scale block strides and tail staging.
Frontend MatMul/DQ and complete Split/Add/DQ fusion follows the approximation
and explicit bias preparation rules in [frontend canonicalization](frontend_canonicalization.md#matmul-dequantization-epilogue-fusion).

Default can also use DEQUANT with an I8 dynamically quantized LHS and
symmetric I8 constant weights. Init hoists the packed RHS. The forward
ColScale and ColSum ops consume the dynamic LHS scale and zero point and
produce inputs to the existing scale and column-correction slots. The
epilogue computes in FP32 and stores FP32 or converts once to FP16. This
form uses the existing MMT4D artifact and layout in Default.


Program-level role analysis preserves every established LHS row coordinate of a
constant last-axis projection and names only the new output N coordinate as
channel. It does not relabel a spatial row as batch after a singleton-axis view.
The input K channel contract is independent of output N. A projection-local
query can resolve unchanged row prefixes through exact unary/view/permutation
relations while the contracted final reshape axis remains unresolved. Mixed or
unknown noncontracted roles defer; broadcast conflicts still fail. External
rank defaults and the no-program-table AxisRoleInterface retain their matrix
fallback, without overriding established producer facts.


常量 RHS 在 `module_init` 打包，forward 按 `[batch..., M, N]` 的各个 batch 轴、
M 块、N 块运行。每个 batch/M 块打包一次裸 lhs `[mb, K]`，所有 N 块复用它；
M/N 尾块使用 `MakeOutputAxisBlock` 的活动长度。`mb/nb/kb` 来自 specialization。
输入和输出分别按绑定 view 的完整逻辑坐标、字节 offset 与行 stride 寻址，输出 N 轴必须连续。

operand 布局与 conv 家族统一为 `(lhs, packed_rhs, bias, min, max, pad)`，后跟量化槽。
线性 matmul 无空间窗口，pad 为共享零向量。kernel 仍为 `spe_pack` 与
`spe_mmt4d[_transb]`；bias/min/max 与量化准备保持原有 ABI。

搜索与 lowering 共用 schedule：保留每条 batch 轴的 output_axis，M/N 的固定 block
分别为 `mb/nb`。lhs pack 依赖 batch+M，compute 依赖 batch+M+N；一个 lhs pack
作为 scratch 计入 TCM，参数准备保持外提。

---

## pd_op.matmul_mmt4d（运行时 rhs）

### profile

```
lhs  X  [batch..., M, K]      （transA 时最后两轴互换）
rhs  Y  [batch..., K, N]      （transB 时最后两轴互换）
bias    [N]                   （可省；epilogue 只描述按列向量）
out    Z  [batch..., M, N]
```

**算子契约与 `pd_op.matmul` 逐槽相同**：九个 operand 槽（`lhs, rhs, bias, feature_scale,
feature_zp, weight_scale, weight_zp, out_scale, out_zp`，float 精度下 3..8 为空），
外加 `transA` / `transB` / `precision`。这个 op 存在的意义是**标记阶段**：
`pd_op.matmul` 在 specialize 之后只应是 `pd_op.matmul_mmt4d_constant`（rhs 是常量权重）
或 `pd_op.matmul_mmt4d`（rhs 是运行时值）两种形态之一；generic `pd_op.matmul` 活到
planner 说明 specialize 被跳过，注册表里没有它的条目，直接 fail loud。

Runtime MatMul output roles inherit the lhs M and rhs N free coordinates after
applying `transA` and `transB`; leading dimensions are matrix batch
coordinates. The contracted axes impose no role equality and cannot be inferred
by backward propagation. Thus Q*K^T retains two position axes, while multiplying
probabilities by value features retains a position and a feature axis. Constant
weight projections keep their established feature signature. Runtime
`MatmulMmt4dOp` does not declare an operand-independent `AxisRoleInterface`.
TileCompiler runtime lowering requires equal operand/output ranks and equal
static batch extents. These extents are compared as integer values, independent
of IR expression identity; actual batch broadcasting remains unsupported.
An equal-shape residual's static feature signature can constrain the external
lhs M and rhs N axes through this exact matrix relation. Constraints are stored
per input axis and honor `transA`/`transB`; neither K nor input batch roles are
inferred from the result. Unconstrained axes retain the rank-based fallback,
and all users of an external input observe the same constraints. Only
shape-preserving unary adapters may be crossed: ordinary reshape/transpose and
established producer signatures remain barriers. Conflicting non-singleton
constraints still fail, as does a feature residual joined to an explicitly
positional score matrix; binary broadcast role equality is unchanged.
The packed N boundary remains `nb`-aligned through the explicit per-axis planning
constraint, even when N has a spatial role; the final active tail is clamped by
the existing kernel. Search and materialized plans consume the same constraint.

mmt4d 分块（`mb/nb/kb/perm_inner`）由 specialization 用 `DecideInnerTileMMT4D` 一次决定、
写进属性，lowering **只重放**不再重新决策（与 conv / constant matmul 同一约定）。

### strategy

```
K  = lhs 的收缩维      kc = ceil(K / kb)      nc = ceil(N / nb)
for batch_coordinate in worker_batch_axes: # 各条前导轴分别循环
  spe_pack(rhs[batch_coordinate, :, tile_N] -> [nc,kc,nb,kb])       # 每个切片一次，被该切片所有 n-block 读
  for mi in [0, ceil(m_tile / mb)):
    spe_pack(lhs[batch_coordinate, mi*mb..] -> [1,kc,mb,kb])
    for ni in [0, ceil(n_tile / nb)):
      spe_mmt4d / spe_mmt4d_transb(packed A, packed B[ni], out[batch_coordinate, mi*mb, ni*nb], K, ...)
```

- RHS packing normally reads the `[N,K]` view with template blocks `(nb,kb)`
  and permutation flags `(P,false)`, where P is the selected matrix layout.
  If K is not element-contiguous, N is provably element-contiguous, and the
  target inventory provides an accelerated equivalent artifact, lowering reads
  `[K,N]` instead: exchange input extents/byte strides, use `(kb,nb,!P,true)`,
  and preserve the source offset and packed destination shape/block strides.
  For K3 FP16 this enables `spe_pack<2,2,8,32,true,true>` instead of scalar
  `spe_pack<2,2,32,8,false,false>` over a transposed storage view. The ABI stride
  guard remains mandatory; unknown strides or unavailable equivalent artifacts
  retain the original general scalar path. Packed capacity and scheduling do not
  change. Only blocks within the active N extent are consumed; unused reserved
  capacity does not require initialization by the permuted pack.
- **两个 pack 都在组内**（constant 形态的 rhs pack 被 `PrepackHoist` 提到 `module_init`），
  所以 schedule 保留每条 batch 轴，再加 `mi / ni`，把两份 pack 与 compute 一起计价，packed A/B
  作为 `ScratchFootprint` 计 TCM。
- 前导轴是 batch：SPMD 把它 1:1 映射到输出 tile，循环在 tile 内走该切片。
- runtime rhs 只读取当前 tile 的 N 区间，packed 缓冲以局部 `ni` 索引；epilogue 仍使用
  全局 `n_start`。物理 packed 容量包含 `ceil(N/nb) * nb` 的尾块填充，不能按未补齐 N 计预算。
- 常量 RHS 的预打包布局跨 tile 共享，仍按全局 `n_start / nb` 索引。

Runtime MatMul supports M-axis halo through additional fixed-mb iterations.
Each iteration packs one LHS microblock and clips its active output rows;
`max_scale` remains one and RHS packing capacity is unchanged. N-axis halo is
not declared: the whole-tile RHS capacity and traffic still use nominal N.
Do not enable column halo without a shared planner/lowering capacity contract.

### fail-loud 约束

- 两个操作数 rank 必须相同且 ≥ 2；前导 batch 轴必须逐轴相等（mmt4d 的 tile 映射是双射，
  没有广播规则）。
- 只支持 `precision == "float"`：当前算法没有运行时整数 RHS 的准备与零点校正契约，
  即使编码参数为常量或零点为零也不支持。QDQ binder 在权重校验和修改图之前拒绝
  非 initializer RHS，保留 DQ → float MatMul → Q，整个链仍由 TileCompiler 执行。
  constant 权重仍可走 INT8 `pd_op.matmul_mmt4d_constant`。
- bias 必须是逻辑 `[N]` 向量；算法的 epilogue 只描述按列向量。
- ONNX Gemm 的非单位 `alpha` / `beta` 不进入本算法。

---

## pd_op.layer_norm

`axis` defaults to -1 and identifies a complete suffix, not a single normalized
dimension. X and primary Y have identical rank/shape/dtype. For normalized axis
`a`, `C=product(shape[a:])`; independent rows are `product(shape[:a])`. Rank one
and axis zero have one row. Gamma and optional beta cover the complete logical
suffix, optionally preceded by singleton dimensions; equal element count on
misaligned axes does not establish affine compatibility. FP32/FP16 affine
matches X; the seven-slot INT8 form retains external FP32 affine and scalar
input/output encoding pairs. Additional statistics results remain unsupported.

### Frontend fusion and logical geometry

A centered-square keepdims reduction over an exact contiguous suffix fuses
directly. Existing non-last single-axis decompositions are represented by
Transpose(move normalized axis last), suffix LayerNorm(axis=-1), inverse
Transpose. Affine singleton views are reshaped to the corresponding vector.
The existing private-intermediate, ordered Pow, parameter dominance and graph
output replacement conditions remain mandatory. Any internal pivot transpose
must preserve normalized coordinates and terminal ordering. See
[frontend rewrite legality](frontend_canonicalization.md#layernorm-rewrite-legality).

### Ownership and physical storage

`LayerNormSpmdParallelInterface::FullOutputAxes` declares every suffix axis;
only independent prefix axes map to the output tile. Affine and encoding inputs
remain complete reads. These constraints are operation-local: LayerNorm keeps
activation coordinate roles without imposing reduction roles on downstream
MatMul or elementwise operators. Workers may partition prefix rows and fuse
with neighbors, but cannot split the normalized suffix.

Live execution uses `IntersectRegions(iteration_region, defined_region)`.
The separate proof rectangle expands every suffix axis to its full logical
interval while preserving whole-region emptiness. `PointwiseRectangleGuard`
and `VerifyPointwiseAccess` must prove complete input availability and output
ownership; an active partial suffix is rejected. Neither proof nor lowering
converts allocation padding into active data.

Logical adjacency does not prove NC-compatible physical storage. For both
feature and output, every non-singleton suffix stride must be the row-major
suffix product times one positive channel step. Input/output steps may differ;
prefix pitches remain independent. Affine requires unit step. Singleton strides
do not move addresses. `AcceptsSectionStorage` checks actual input, output and
affine slots before aliases/writer redirects; bufferization materializes rejected
input aliases or declines section redirects transactionally. Lowering repeats
the physical proof defensively. No new alias family is authorized.

### Lowering and budget

`LowerLayerNormalization` batches the last prefix coordinate and explicitly
loops over earlier prefix coordinates. Axis zero emits one row without indexing
a prefix axis. Each invocation derives independent byte offsets and row/channel
strides from bound input/output storage. Gamma is a dense C-vector physically;
missing beta emits null and offset zero before attempting to bind that slot.
The unchanged `MakeSpeCall` contract supplies all 16 floating or 20 INT8 read
arguments and the output write dependency; CodeGen only renders the registry.

Scalar/RVV `spe_layernorm_nc` keeps the existing FP32 moment variance
`E[x^2]-mean^2`, with double subtraction/sqrt for C>1. Cancellation limits and
C=1 behavior remain unchanged; see the [kernel contract](../okf-helper/references/nn.md#spe_layernorm_nc).
Floating workspace is unused/nullable and budgets zero bytes. INT8 uses
`spe_layernorm_quantize_nc<int8_t>`: S8 -> FP16 -> S8, external FP32 affine,
three C-element FP16 workspace segments and existing rounding boundaries.
`LayernormQuantizeWorkspaceElements(C)` is shared by allocation and the checked
`6*C` per-worker budget. An unsatisfied minimum budget is an explicit failure;
the suffix cannot be split to bypass it.

The fixed work ledger uses full-suffix C and materialized prefix rows, including
bounded prefix halos. Floating feature traffic counts two reads; INT8 counts
one S8 feature read. Arithmetic uses the existing per-element/per-row proxy and
charges INT8 affine conversion per actual prefix-loop kernel call. Only feature
operand 0 belongs to this declared ledger; affine/encoding boundary accounting
is unchanged. This adds no calibrated latency, macro-loop choice or performance
claim.

## Shared Softmax and LogSoftmax scheduling

Both operators use `SoftmaxSpmdParallelInterface` and `LowerSoftmax`: the
reduction axis is complete, while independent axes are distributed over workers.
NC batches adjacent rows; CN batches contiguous last-axis columns. Other axes
remain explicit loops, preserving independent input/output physical pitches and
nonzero worker origins without flattening partial rectangles across gaps.

Specialization selects `column_tile` for both operators through
`DecideSoftmaxColumnTile`, bounded by per-core TCM capacity. Budget and lowering
use `min(column_tile, logical_last_extent)` as the CN capacity; each call further
clips its live width. `SoftmaxWorkspaceElements` supplies the single allocation
contract: NC `c+8` floats (including the RVV FP16 row-max slots), CN
`n*(c+1)` floats. Each worker reuses its workspace across serial calls.
Both operators lower into `spekernel_ext`. The kernel name selects ordinary
or logarithmic normalization, and the scheduling and allocation rules are shared.

LogSoftmax stages centered FP32 logits and computes their exponential sum before
writing `x-max-log(sum)`. It never derives logs from rounded FP16 probabilities.
New generated calls provide workspace; the kernel retains its null-workspace
streaming path for old EPC bundles. Input section-storage eligibility remains
axis-inclusive suffix continuity, and the nine-argument call ABI is unchanged.

## Layout-aware int8 Add execution

Ordinary lowering normalizes a rectangle once with `MakePointwise2DLoopNest`
and emits it through `Binary2DCall`. After ordinary function optimization,
`PointwiseExecutionPass` reads that actual call's geometry, byte addresses,
encodings and kernel attributes. `ResolvePointwiseExecutionProfile` uses the
same `KernelAbi` selector as codegen and enables only the calibrated K3 RVV
signed-int8, per-tensor, nonbroadcast Add implementation. `TargetCapabilities`
contains hardware facts rather than an Add profile. Unknown bounds, unsupported
implementations and possible input/output aliasing keep direct execution.

`PointwiseExecutionPlan` ranks compact row chunks. Each noncontiguous operand
is copied independently with `spe_memcpy2d<1>`; dense operands keep their existing
DDR/TCM view. Strided output uses compact TCM and writeback. The pass admits
candidates against the complete group's physical scratch layout and replaces
only that call site. Ordinary `eltwise.cc` does not receive or replay plans.
The group, worker grid, output window, encodings, frozen schedules, section
buffers, offsets and pitches remain unchanged.

Geometry proof uses actual enclosing For minima and extents, enumerating only
variables referenced in rows/cols. Constant geometry requires no enumeration.
The proof budget is 4096 points; unknown or larger domains retain direct calls.
This bounds compile effort and is not a performance threshold. Broadcast and
changing active column widths are not flattenable by this profile.

Every flattened int8 Add interval is emitted as a multiple-of-VLMAX main call
and a separately guarded tail of at most VLMAX elements. VLMAX is
`2 * VlenBytes()` for the current e8,m2 Add ABI. This avoids a stale-VL input
read in the existing floating fallback for non-aligned lengths; quantization
parameters and arithmetic are unchanged. Neither call executes for zero length.
The generated calls carry `spe.pointwise_row_chunk` and
`spe.pointwise_stage_mask` diagnostics (lhs/rhs/output bits).

### DepthToSpace materialization

`pd_op.depth_to_space` is an atomic rank-four layout operation, distinct from
reshape aliases and ordinary axis permutations. It supports DCR (the ONNX
default) and CRD with positive static geometry and `blocksize`. Import records
NCHW for ONNX-domain nodes and NHWC for ORT internal-NHWC nodes using the preserved
node domain, and seeds the corresponding batch/spatial/channel result roles.
`paddle/frontend/utils.h` shares shape, overflow, attribute and dtype validation
between EP capability, backend dispatch and import. Supported payloads are
f32/f16/s8/u8/s32 with identical input/output types. The EP advertises this
operator for Default and TileCompiler. Default owns a native byte-copy dispatch;
this section describes the unchanged TileCompiler lowering.

`LowerDepthToSpace` iterates `(n,c,h,dh,dw)` and copies W strided elements per
existing `spe_memcpy2d` call. Input channel is `(dh*b+dw)*C+c` for DCR and
`c*b*b+dh*b+dw` for CRD; destination is `(n,c,h*b+dh,w*b+dw)`. Layout axes and
bound storage strides provide physical addresses. No reshape-role relaxation,
new optimizer pass, kernel ABI, TCM scratch, or model-dependent specialization
is involved. The initial strategy favors bounded implementation scope over
parallel copy performance.

### Declared layout determines Resize result roles

TileCompiler `pd_op.resize2d` establishes rank-four output roles from its explicit `data_format`,
using the same validated layout-role helper as DepthToSpace. It does not inherit
roles through the elementwise unary rule. A graph input can remain NCHW and
reach NHWC Resize through a singleton-channel metadata reshape; the rank-based
graph-input fallback cannot identify that adapter's layout. Resize's declared
layout is authoritative for its result and therefore for a following Add.
This leaves strict reshape/broadcast consistency checks and graph-input default
behavior intact. The Resize capability and lowerer continue to support NHWC
only; the shared role helper does not widen that capability. The shared frontend
also assigns explicit NWC/NDHWC roles to `resize1d`/`resize3d` for Default; neither
operation has a TileCompiler SPMD interface or lower.

### 单轴 permute 的通用拷贝路径

`PermuteMoveAdmissible` 共同决定声明和 lowering 是否使用专用二维转置族。
带非单例尾部的前轴重排不能假设 `spe_permute` 支持任意 inner stride，改用既有
`CopyRegion`：按同一 bijective access descriptor 验证输入和输出，证明共同连续后缀后
使用 `spe_memcpy2d`，其他轴循环。不增加 kernel ABI 或临时缓冲。
该路径沿用未声明数据搬移族的通用成本：group boundary 统计 DDR 读写，内部边统计
Level-C 读写，输出元素数计搬移工作；专用转置族的 staging scratch 与 schedule 不套用于它。

Softmax and LogSoftmax preserve their input axis roles on outputs. Their complete
reduction extent is an operation constraint, not a propagated `kReduce` role.
Both operators declare their normalized axis through `SpmdParallelInterface::FullOutputAxes`; strategy search and frozen
window validation keep that output axis whole while distributing independent
axes. This permits elementwise joins of branches normalized along different
axes without weakening layout-conflict checks. Incompatible branch tilings
remain separate groups. LayerNorm likewise preserves activation coordinates;
its complete-row constraint remains local to FullOutputAxes, scheduling and
lowering coverage checks, so residual joins do not inherit a Reduce label.
Partial constant-projection row queries may traverse same-shape LayerNorm
activation operand zero; this proves existing row coordinates while only the
projection names its contracted feature axis. Mixed retained rows and unanchored
feature views still reject.

Legacy ONNX LogSoftmax suffix semantics are canonicalized into explicit
reshape operations before strategy selection. The lowering contract therefore
always contains one reduction axis, independent of the ONNX schema version.
Softmax lowers to `spekernel_ext::spe_softmax_nc/cn`.
LogSoftmax lowers to `spekernel_ext::spe_log_softmax_nc/cn`, computing
`x - max(x) - log(sum(exp(x - max(x))))` directly. It never materializes rounded
FP16 probabilities, so finite large logit gaps do not become negative infinity
through probability underflow. Both operators use the same workspace and
TCM-bounded column strategy described above.

`LowerSoftmax` proves complete reduction ownership for both operators before emitting calls and
iterates only the worker's live output rectangle. NC batches the adjacent row
axis with separate input/output byte pitches; rank-one inputs use one row.
CN batches contiguous last-axis columns, with separate reduction pitches and
`n=min(column_tile, remaining_live_columns)`. Other independent axes remain
explicit loops, preserving gaps between physical slices. Nonzero origins use
the bound storage maps; inactive workers guard both pointers and calls. The
nine-argument kernel ABI and conservative section-storage eligibility are
unchanged. For `[1,512,512]` with eight workers, row or column partitioning can
give `[1,64,512]` or `[1,512,64]` respectively, without model-specific rules.

## ConvTranspose

The shared frontend specializes `pd_op.conv{1,2,3}d_transpose` into matching
rank-specific `Conv{1,2,3}dTransposeMmt4dOp` and
`Conv{1,2,3}dTransposeMmt4dPackWeightOp`. Default consumes all three static
ranks; TileCompiler admits only the existing 2D family. The checked common
builder enforces each semantic rank and preserves actual activation rank.
Constant weights have IO[spatial] order, with groups, leading/trailing pads,
dilation and resolved output domain normalized before specialization.
Floating bias becomes FP32 and optional clip bounds remain scalar. Constant-fed
weight DQ and packing share module initialization; ineligible QDQ remains
around the floating computation. Symmetric QDQ uses the native INT8 contract.
See [frontend normalization](frontend_canonicalization.md#convtranspose-import)
and [quantization contract](qdq_lowering.md#native-int8-convtranspose).

The init-time pack produces `[G, T, ceil(OCg/nb), ceil(ICg/kb), kb, nb]`
where T is the product of spatial kernel dimensions
for FP32 (perm_inner=true), or inner `[nb,kb]` for FP16.
Each tap owns its output-channel padding; reduction is ICg, independent of T.
Constant preparation and weight-copy passes recognize the new pack, so IOHW
reordering is performed once in module init without an additional full-size
reordered tensor.

`DecideConvTransposeMmt4d(dtype)` freezes `matrix_kernel`, `pack_pad_row`
and mb/nb/kb/perm_inner before constant preparation. Dtype fixes
the public matrix layout; hardware and build capabilities select its actual
architecture. Both families have public scalar instances:

| Dtype / col | Matrix | Block / RHS inner order | Feature pack |
|---|---|---|---|
| FP16 | public `spe_mmt4d`, NONE; scalar/IME2 | 16x32x8 / `[nb,kb]` | public 16x8, full zero row |
| FP32 | public `spe_mmt4d_transb`, NONE; scalar/RVV | 8x32x8 / `[kb,nb]` | public 8x8, scalar/dynamic-VL RVV |
| INT8 / INT32 | public `spe_mmt4d_quantize`, NONE; scalar/IME2 | 16x32x16 / `[nb,kb]` | public 16x16, full input-zp row |

All feature packs use public `spekernel::spe_pack` with the nine-argument
byte-memref contract. The public 2/4-byte 8x8 false/false RVV instances are
VLEN-independent and honor arbitrary K pitch; the shared artifact selector
keeps legacy RVV/IME2 instances contiguous-only. No pack namespace attribute
or extension entry is needed. FP16 reserves an aligned Kp zero row
on every target, matching IME2's full-row pad reads. The shared scratch plan
prices it in schedule and lower. Matrix selection does not depend on capacity;
a minimum plan exceeding available TCM raises ResourceExhausted. No smaller
private matrix layout is retained as a resource fallback.

Lower emits only the public 15-argument matrix ABI and supplies a declared
float epilogue object for NONE. INT8 supplies only its per-tap columns-sum
correction in that object. Floating bias/clip occur after FP32 overlap; native
INT8 bias/scale/requantization occur after INT32 overlap. The compute throughput estimate uses the actually selected artifact:
public scalar uses the generic rate, and actual IME2 uses the matching FP16/INT8 matrix
rate, respecting compiled capability masks. For floating inputs, full-K FP32 accumulation rounds
once to the col dtype; different public architectures need not be bitwise
identical in reduction order.

Each floating output-row/channel tile runs one ordered computation (native INT8
uses i32 col/state, x_zp padding, per-tap correction, and one final
scale/normalized-bias/requantization):

```
clear FP16 aligned zero row (when needed) and FP32 accumulator
for each kernel row contributing to this output row:
    for each kernel column with a nonempty input interval:
        pack NHWC input channels -> [mc,kc,mb,kb]
        copy this group's tap/N weight block to TCM
        packed MMT4D -> one tap's T-typed column values
        col2im: accumulator += float(column)
finalize: FP32 bias / clip -> one cast -> pitched output store
```

A kernel row is rejected by stride divisibility and original input bounds before
forming input pointers. For `KH=SH,DH=1`, the output phase directly selects its
only possible kernel row; K8S8 therefore runs at most eight GEMMs per output row.
Column intervals are clipped to the original input and owned output domains
before any pack/GEMM. The complete input-channel reduction stays in each GEMM;
FP16 converts each GEMM contribution once, then overlap accumulation remains
FP32. Absent clipping bounds are true FP32 infinities, preserving the final
cast's overflow behavior instead of silently saturating to the finite FP16 range.
Bias is applied once, including output-padding or explicitly expanded
output positions that receive no contributions.

Fixed col2im selection requires a registered input/output dtype pair and geometry,
plus unit dilation. Both fixed and common calls explicitly carry `spe.dtype`
and `spe.out_dtype`: floating paths use F16/F32 or F32/F32, and native INT8
uses I32/I32 through the same dual-type template family.
The required fixed families are K2S2, K3S3, K4S4, K8S8, K1X4S1X1 and K1X8S1X8.
Other admitted geometry uses the common runtime kernel with the same contract.
The generic group's output-channel alignment applies; a worker can own several
whole groups, and the lowering loops over them. Weight offsets explicitly follow
`[group,tap,nc,kc,kb,nb]`, rather than ordinary convolution's weight-block formula.

The input is a materialized DDR group boundary. Output blocks retain independent
ownership and arbitrary physical H/W pitches with contiguous C. The shared
schedule, not an unbounded column workspace, owns all temporary storage. A
minimum or replayed footprint exceeding available TCM raises ResourceExhausted
with block, ICg and required/available bytes; this is not a compile-time fallback.

### Default ConvTranspose execution

Default owns complete `(batch, group, depth, height, width-tile, channel-block)`
output stripes. Width tiles have at most the selected matrix M block, keeping
scratch bounded independently of input/output image size and stride. Each owner
clears FP32 or I32 accumulation once. For each valid depth/H/W tap it packs the
contributing contiguous-channel input rows, executes the public complete-K
matrix into a temporary col tile, and calls existing single-tap col2im.
After all contributions, one finalization writes bias/clip or scale/bias/RNE,
including output-domain holes. Depth is a scheduling loop with its own stride,
dilation and pad; only kernel calls project 1D to height one or select a 3D depth
slice. Actual batch/depth/height/width byte pitches are preserved.

Packed weights and quantization metadata belong to module initialization.
Runtime bias remains runtime. Dispatch owns kernel pointers and geometry only;
externally planned per-worker workspace holds feature pack, col, accumulation
and the aligned Kp pad row. No full im2col or zero-insert feature tensor is
materialized. The public dtype/block tuples above are unchanged, including
scalar fallback when the target lacks their accelerated kernels. No performance
claim follows from this fallback. TileCompiler's capacity-bound scratch gate
is applied only to its own consumer; Default sizes ordinary workspace.


## Masked attention whole operators

Four-input `pd_op.attention` and five-input `pd_op.swin_attention` preserve one
and two ordered additive score stages, respectively. Their shared frontend
validator requires rank-four self-attention and same-dtype masks broadcasting
to `[B,H,S,S]`. Attention carries three or four actual descriptors;
SwinAttention has independent Prepare/Forward symbols and five required descriptors.
Both reuse the whole-operator registry, full byte-stride views and query-row worker
partitioning. The original unmasked three-input ABI remains valid.
