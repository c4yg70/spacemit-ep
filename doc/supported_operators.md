# SpacemiT-EP 支持算子列表

The main legacy operator inventory below describes `default_legacy`
(`src/backend/default_legacy/`). The PIR implementation in `src/backend/default/` is now
`default`; its executable coverage is documented in [Default coverage](#default-迁移范围).


> 数据来源: `src/frontend/spacemit_op_manager.cc`
> 版本: 2.0.2+beta2
> 共计 **58 个 ONNX 算子**（DepthToSpace 在启用 Default 或 TileCompiler 时注册）

## 数据类型说明

| 集合名称 | 包含类型 |
|---------|---------|
| `float_dtype` | float32, float16 |
| `full_dtype` | float32, float16, int32, uint32, int8, uint8, bool |

---

## TileCompiler primitive schemas

`Erf`, `Sqrt`, `Log`, `Sin`, `Cos`, `Neg` and `Softplus` have standalone FP16/FP32 lowering with matching input/output
shapes and types, for ranks one through four. `Pow` supports matching FP16/FP32 operands under ordinary
broadcasting; mixed integer exponents are declined. `ReduceMean` supports static
contiguous axes (including negative axes after normalization), matching
FP16/FP32 types, input ranks one through four, and positive-rank outputs. Constant axes inputs must have been
folded into an axes attribute; unresolved axes are declined. Empty axes mean
all-axis reduction unless `noop_with_empty_axes=1`, which is an identity copy.
`keepdims=0` is supported only when the result retains at least one dimension.
These backend guards are independent of whether LayerNorm/GELU frontend fusion
matches. See [primitive lowering contracts](tile_compiler/op_strategy.md#standalone-normalization-primitives).

`PRelu` supports matching FP16/FP32 data and slope with static positive data
shapes of rank one through four. The slope broadcasts to the unchanged data
shape. Quantized models retain explicit Q/DQ around this floating-point
operation; fused int8 PRelu is not a frontend capability.

TileCompiler also admits validated static `Squeeze`/`Unsqueeze` views, including
logical scalars represented by unit storage. Supplied axes must be constant
int64 vectors already folded into metadata. See [shape-view contracts](tile_compiler/op_strategy.md#static-squeeze-and-unsqueeze-views).
`Gather` has native TileCompiler lowering for constant
int32/int64 scalar or positive static tensor indices, positive static data of
any rank and a non-scalar result. Import creates one native `pd_op.gather`
with a static axis and an explicit
`index_is_scalar` marker for logical scalars using `[1]` backing storage.
Frontend optimization converts proven constant logical scalars to Slice + Reshape
after attention matching; true unit vectors and ND indices remain native Gather.
Runtime indices, zero extents and scalar results remain declined.
Target-selected scalar/RVV extension kernels normalize negative indices and copy output stripes;
SPMD partitions independent output coordinates, including scalar-index gathers. See [Gather contracts](tile_compiler/op_strategy.md#native-constant-gather-import).

TileCompiler supports static positive-step `Slice` with initializer bounds and
axes. Explicit steps must be folded into metadata; reverse and empty slices
are declined. See [view storage](tile_compiler/bufferization.md).

Before backend partitioning, Concat contributions from statically proven empty
Slice results may be removed. Constant Slice bounds must independently prove the
complete declared shape; a declared zero alone is insufficient. Observable Slice
results are preserved. This does not extend runtime empty-tensor support; see
[frontend normalization](tile_compiler/frontend_canonicalization.md#empty-slice-contributions-to-concat).

`RotaryEmbedding` uses a contrib whole operator for FP16/FP32 rank-three/rank-four
inputs and rank-three runtime cosine/sine caches, with interleaved or split-half
rotation and an optional partial prefix. See [RotaryEmbedding contract](tile_compiler/operator_call.md#rotaryembedding-contract).

Default admits static 1D/2D/3D `ConvTranspose` with matching FP16/FP32
channel-last activations, constant IO[spatial] weights and optional constant or
runtime channel bias. Its semantic, algorithm and initialization operations keep
actual rank. Groups, dilation, asymmetric pads, output padding and explicit output
shape share checked ONNX geometry. The native dispatch streams existing matrix,
col2im and finalization kernels with bounded per-worker workspace; all spatial
contributions complete before bias/clip/output conversion. TileCompiler retains
its static 2D NHWC boundary and TCM admission checks.

Symmetric F32 QDQ fuses to native INT8 packing, INT32 matrix and overlap
accumulation, followed by one INT8 requantization. Weights require scalar or
IO[spatial] axis 1 scales, repeated across groups; x/y encodings are per-tensor.
Unsupported native encodings retain initializer-fed weight DQ and floating
ConvTranspose. Runtime weights and unresolved dynamic geometry are not admitted.
See [ConvTranspose import](tile_compiler/frontend_canonicalization.md#convtranspose-import)
and [algorithm strategies](tile_compiler/op_strategy.md#convtranspose).

## 计算密集型算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Conv | `SpineConvNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_conv.cc` |
| ConvTranspose | `SpineConvNodeCapability` | float_dtype | 同输入 | `src/backend/default/spine_convtranspose.cc`; DefaultLegacy: `src/backend/default_legacy/spine_conv_transpose.cc`; TileCompiler: `src/paddle/cinn/hlir/spe/nn.cc` |
| Gemm | `SpineGemmNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_gemm.cc` |
| MatMul | `SpineGemmNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_matmul.cc` |
| DynamicQuantizeMatMul | `SpineNodeDefaultCapability` | float32 | float32 | `src/backend/default_legacy/spine_dense_operator.cc` |
| DynamicQuantizeLSTM | `SpineNodeDefaultCapability` | float32 | float32 | `src/optimizer/spine_decompose_dynamic_quantize_lstm.cc` |
| LSTM | `SpineNodeDefaultCapability` | float32, float16 | 同输入 | `src/backend/default_legacy/spine_lstm.cc` |
| MatMulInteger | `SpineNodeDefaultCapability` | int8, uint8 | int32 | `src/backend/default_legacy/spine_dense_operator.cc` |

## 归一化算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| BatchNormalization | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_batchnorm.cc` |
| LayerNormalization | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_layernorm.cc` |
| InstanceNormalization | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_instance_normalization.cc` |

## 激活 / 一元算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Relu | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| LeakyRelu | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Sigmoid | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Swish | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| HardSigmoid | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| HardSwish | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Clip | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Elu | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Gelu | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Celu | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Erf | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Sqrt | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Abs | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Log | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Reciprocal | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Softplus | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Softsign | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Sin | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Cos | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Tan | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Sinh | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Cosh | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Tanh | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Floor | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |
| Ceil | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_unary.cc` |

## 二元算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Add | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_binary.cc` |
| Sub | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_binary.cc` |
| Mul | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_binary.cc` |
| Div | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_binary.cc` |
| Pow | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_binary.cc` |
| PRelu | `SpineNodeDefaultCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_binary.cc` |

## 池化算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| MaxPool | `SpinePoolNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_pool.cc` |
| AveragePool | `SpinePoolNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_pool.cc` |
| GlobalMaxPool | `SpinePoolNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_pool.cc` |
| GlobalAveragePool | `SpinePoolNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_pool.cc` |

Padded AveragePool with `count_include_pad=0` (also its ONNX default) is admitted
only when Default is enabled and both TileCompiler and MLIR are disabled.
`SAME_UPPER`/`SAME_LOWER` require the same permission even without explicit
`pads`. Legacy DefaultImpl admission remains limited to include-pad or no-pad
AveragePool; its implementation is unchanged.

## 归约算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| ReduceMean | `SpineReduceNodeCapability` | float_dtype | Same input dtype | Default: `src/backend/default/spine_reduce.cc`; legacy remains separate |
| ReduceMax / ReduceSum | `SpineReduceNodeCapability` | float_dtype; Default Max also int8 | Same input dtype | Default: `src/backend/default/spine_reduce.cc` |
| ArgMax / ArgMin | `SpineNodeDefaultCapability` | float32, float16, int8 | int64 | Default: `src/backend/default/spine_arg_reduce.cc` |

## 比较算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Equal | `SpineNodeDefaultCapability` | full_dtype | uint8, bool | `src/backend/default_legacy/spine_compare.cc` |
| Greater | `SpineNodeDefaultCapability` | full_dtype | uint8, bool | `src/backend/default_legacy/spine_compare.cc` |
| GreaterOrEqual | `SpineNodeDefaultCapability` | full_dtype | uint8, bool | `src/backend/default_legacy/spine_compare.cc` |
| Less | `SpineNodeDefaultCapability` | full_dtype | uint8, bool | `src/backend/default_legacy/spine_compare.cc` |
| LessOrEqual | `SpineNodeDefaultCapability` | full_dtype | uint8, bool | `src/backend/default_legacy/spine_compare.cc` |

## 张量操作算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Concat | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_concat.cc` |
| Split | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_split.cc` |
| DepthToSpace | `SpineDepthToSpaceNodeCapability` | float32, float16, int8, uint8, int32 | Same input dtype | Default: `src/backend/default/spine_depth_to_space.cc`; TileCompiler: `src/paddle/cinn/hlir/spe/transform.cc` |
| Transpose | `SpineTensorNodeCapability` | float32, int8, float16 | 同输入 | `src/backend/default_legacy/spine_transpose.cc` |
| Reshape | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_reshape.cc` |
| Flatten | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_reshape.cc` |
| Unsqueeze | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_reshape.cc` |
| Squeeze | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_reshape.cc` |
| Gather | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_gather.cc` |
| Slice | `SpineTensorNodeCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_slice.cc` |
| Resize | `SpineResizeNodeCapability` | float32, float16, int8 | 同输入 | Default: `src/backend/default/spine_resizend.cc` (1D/2D/3D); legacy: `src/backend/default_legacy/spine_resize.cc` |

## Softmax

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Softmax | `SpineSoftmaxNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_softmax.cc` |
| LogSoftmax | `SpineSoftmaxNodeCapability` | float_dtype | 同输入 | `src/backend/default_legacy/spine_softmax.cc` |

Shared provider normalization evaluates unobservable single-consumer
`Log(Sigmoid(x))` as `-Softplus(-x)` for matching static FP16/FP32 shapes.
Both backends preserve finite log probabilities beyond FP16 Sigmoid underflow.
TileCompiler Softplus admits the attribute-free ONNX schema only; its scalar
kernel uses a stable log1p formulation.

Default LogSoftmax selects stable scalar/RVV extension NC/CN kernels directly,
without materializing Softmax probabilities. Opset 13 and later reduce only the
specified axis (default `-1`); older versions flatten all dimensions from the
axis onward (default `1`). Explicit Cast and QDQ boundaries are retained; no
quantized LogSoftmax fusion is enabled. Import canonicalizes older schemas to
reshape → single-axis LogSoftmax → reshape, so both Default and TileCompiler
use the same stable single-axis lowering. TileCompiler admits legacy schemas
only when every source dimension is static and positive; Default also handles
dynamic and empty inputs.

## 类型转换

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Cast | `SpineNodeDefaultCapability` | full_dtype | full_dtype | `src/backend/default_legacy/spine_cast.cc` |

## 条件算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| Where | `SpineNodeDefaultCapability` | full_dtype | 同输入 | `src/backend/default_legacy/spine_where.cc` |

## 量化算子

| 算子 | Capability | 输入 dtype | 输出 dtype | 源文件 |
|------|-----------|-----------|-----------|--------|
| QuantizeLinear | `SpineNodeDefaultCapability` | Default: float32/float16; Legacy: float32 | int8, uint8 | `src/backend/default_legacy/spine_qlinear.cc` |
| DequantizeLinear | `SpineNodeDefaultCapability` | int8, uint8, int32 | Default: float32, plus float16 for int8/uint8; Legacy: float32 | `src/backend/default_legacy/spine_deqlinear.cc` |
| DynamicQuantizeLinear | `SpineNodeDefaultCapability` | Default: float32/float16 | Y: uint8 or project int8; scale: float32; zero point: Y dtype | Default: `src/backend/default/spine_dynamic_quantize_linear.cc` |

Default Q/DQ accepts immutable F32/F16 scalar or per-axis scales. QuantizeLinear-23
resolves omitted/zero `precision` from scale dtype and supports explicit `FLOAT`
or `FLOAT16`. Import records independent `quantize_dtype` metadata; the selected
kernel casts both operands, divides in that dtype, rounds to nearest even, adds
zero point, then saturates. ONNX19/21 F16 data/scale also use half division.
Manual graphs without an operator version and older F32-scale graphs retain
existing FP32 reciprocal arithmetic. BF16/FP64 precision and blocked encodings are rejected.
ONNX integer `precision`, `output_dtype`, and `saturate` are validated before PIR
normalization; they are not PIR's string computation `precision`. Nonzero
`output_dtype` must match the declared result. DQ23 omitted/zero `output_dtype`
requires the result dtype to match scale storage; an explicit supported override
is retained as the PIR result type. Unsupported integer/real pairs are not admitted.
Default unary/binary and extended-normalization fusion retain `quantize_dtype`;
other consumers keep explicit Q boundaries. TileCompiler does not admit/lower
this explicit division contract.

TileCompiler additionally supports signed-int8 Q/DQ boundaries with float32 or
float16 real tensors, constant float32 scales, and constant int8 zero points.
Parameters may be scalar or match a static per-axis extent; blocked QDQ is
rejected. Quantized compute uses the ordinary fused operator interfaces described
in [QDQ lowering](tile_compiler/qdq_lowering.md).

### DepthToSpace (Default and TileCompiler)

支持静态正尺寸四维输入、正整数 `blocksize`、DCR（默认）与 CRD 模式；
通道数须被 `blocksize²` 整除，输出尺寸必须准确匹配。ONNX NCHW 与 ORT
内部 NHWC domain 使用显式布局，支持相同输入/输出 dtype 的位精确搬移。
The capability is registered for Default and TileCompiler. Default uses the same byte-copy mapping with actual positive pitches and distinct output storage. Other backends are unchanged.

## TileCompiler fused Attention

The frontend can fuse static FP32/FP16 self-attention primitive graphs into
`pd_op.attention`, including split/merge head transposes and transposed-output
MatMul cores. Q/K use `[B,S,H*Dq]` or `[B,H,S,Dq]`; V/output use the same layout
with independent width Dv. Batch, sequence and head counts agree; Q/K shapes
are equal. Execution of internal QDQ is unsupported; eligible
private QDQ may be omitted under the documented floating-approximation policy.
This contract applies to TileCompiler fusion; the DefaultImpl explicit
Attention schema is unchanged.
The interface requires `q_num_heads`; optional `kv_num_heads` defaults to it
and must equal it when supplied (GQA/MQA are unsupported). Proved channel-major
QKV and shared-V restoration closures use packed rank-three Attention without
external head-layout transposes. Independent `q_scale`, `k_scale`,
`v_scale`, `qk_scale` attributes, each defaulting to `1.0`. Q/K/V are scaled
before their matrix products; `qk_scale` multiplies scores before Softmax.
The unmasked three-input form lowers through the contrib whole-operator ABI; this does not add admission
for legacy ONNX Attention schemas. See [the contract](tile_compiler/operator_call.md#attention-contract).

The frontend also fuses rank-four additive-mask cores: one Add becomes
`pd_op.attention` with optional fourth `attention_mask`; two ordered Adds become
`pd_op.swin_attention(Q,K,V,attention_mask,shift_mask)`. Both masks of
SwinAttention are required. Masks share Q/K/V dtype and broadcast into
`[B,H,S,S]`; the two additions retain independent FP16/FP32 rounding. Only
proved leading-singleton score views are absorbed. Masked Attention uses four
actual contrib descriptors; independent SwinAttention Prepare/Forward symbols
use five. Both share validated byte-stride mask reads and ordered same-dtype
Adds in packed/reference execution, with disjoint query-row worker partitions.
Existing unmasked Attention execution remains available.

## Default 迁移范围

Default 由 Provider Option `SPACEMIT_EP_IMPL_BACKEND=default` 选定，完整 SpineGraph 直接交给 `SpineDefaultGraphExecutor`，跳过 SpineGraphTransformer，复用完整 TileCompiler 前端及 Stage2，以共享语义/算法 pd_op 和 OperatorItem 执行，SpineGraph 导入默认 channel-last。OperatorItem 按算子族组织文件：`spine_convnd.cc` 包含 Conv 及其 weight pack、column correction/scale 操作，`spine_matmul.cc` 包含 MatMul 及其 weight pack，`spine_poolnd.cc` 包含 Pool；Binary/Unary 也保留家族归并。各具体 PIR op 的 Item 类、工厂函数与注册映射保持独立；具体 dispatch 按算法合同实现。单轴置换及其 expand 入口统一放在 `spine_permute_single_axis.cc`，Q/DQ/Requantize 入口统一放在 `spine_quantize_linear.cc`。

注册表只接受导入/优化后的真实 `pd_op` 名称，源 ONNX 名称不会作为别名再次注册。Unary/Binary 仍按家族组织 kernel 选择，使用 PIR 类型和属性；ONNX 属性拼写仅由 importer 转换。

Default graph ports remain fully compact. The internal layout contract requires
contiguous final C elements; outer W/H/D/B may have independent positive,
element-aligned byte pitches without physical overlap. This applies to both
inputs and outputs of runtime Unary/Binary, Cast, Q/DQ/Requantize, Conv/MatMul,
Pool/Resize, normalization, movement and contrib adapters within their existing
dtype/algorithm contracts. Constants and prerun payloads remain immutable and
compact. Kernel functions are retained across redispatch; physical geometry,
workspace and scheduling refresh together. Native row/tile staging is bounded,
with no generic full-value compaction adapter. test/backend/default/operator continues to test
source-graph numerical correctness using compact ports; targeted internal
layout/lifecycle and guard tests live in test/backend/default/runtime.


| 算子 | 当前实现 |
|---|---|
| Conv1D/2D/3D | FP32/FP16 通用 MMT4D；signed INT8 输入/权重的通用 MMT4D，支持浮点输出或 INT8 requant 输出 |
| DepthwiseConv2D | 专化 `conv2d_dw`，FP32/FP16/INT8；使用外部 packed weight、pad 和 epilogue 参数，保留 channel tail 与动态空间 shape |
| DirectConv2D | 独立 SPE Direct 内核实现，按旧后端的架构、窗口、stride/dilation、dtype 与实际 kernel artifact 筛选；FP16 及静态 INT8 路线 |
| Conv2DExpand | 独立 INT8 dispatch；逻辑 NHWC/OIHW，group=1、stride=2、dilation=1、方形 3/6/7 核、C=1..4、对称权重；按实际 artifact 支持 I8/F32/F16 输出 |
| Conv + Add | Default-only Stage2 fusion for static INT8 NHWC Conv2D, group=1, k1/s1/d1/p0, same-shape internal residual; legacy real-domain inplace epilogue, K1 HP and K3 ordinary/HP; TileCompiler keeps separate operations |
| Split | first/final PIR axis supports admitted offset views; otherwise 1/2/4 字节同类型位级复制，多输出、负轴、常量 sections 输入或旧 split 属性、隐式等分及 num_outputs 尾段；支持空分段与动态数据 shape |
| Concat | first/final PIR axis supports admitted producer-to-destination slices; otherwise 1/2/4 字节同类型位级复制，可变数量输入、负轴、空输入分段；全常量子表达式复用 prerun，运行时支持动态数据 shape |
| Slice | 1/2/4 字节位级复制；不可变 INT32/INT64 参数或旧属性，负轴、正负步长、边界截断及空结果；动态数据 shape，暂不支持运行时 bounds |
| PermuteSingleAxis | 1/2/4/8 字节位级布局搬移，单轴方向、通用 stride 路径及 A100 TCM 分块；8 字节使用 memcpy2d |
| MaxPool / AveragePool / GlobalMaxPool / GlobalAveragePool | Default local rank-3/4/5 (1D/2D/3D), global rank-3/4/5; FP32/FP16 max/avg and static per-tensor signed INT8; max preserves encoding, avg permits independent output encoding; single output, no indices; TileCompiler local execution remains 2D |
| MatMul / Gemm | Constant B uses `matmul_mmt4d_constant`; variable A/B MatMul uses `matmul_mmt4d`, with FP32/FP16 and fixed per-tensor INT8, rank >=2 and bidirectional leading-axis broadcast |
| ReduceMean / ReduceMax / ReduceSum | F32/F16; Default signed INT8 Mean/Sum through per-tensor F32 QDQ, encoding-preserving INT8 Max; immutable axes attribute/input, negative and nonconsecutive axes, known-rank dynamic extents, keepdims or logical scalar output, empty-axes noop; nonempty reduction domains |
| ArgMax / ArgMin | F32/F16/I8 to I64, one fixed axis, first/last ties, known-rank dynamic extents and scalar results; F16 currently uses the existing scalar Arg tuple |
| DynamicQuantizeLinear | Standard F32 to U8; project extensions F16 input and explicit `dtype=INT8` output; three outputs with scalar F32 scale and matching scalar zero point; finite nonempty input and representable positive scale/reciprocal |
| DepthToSpace | Static rank4 DCR/CRD, explicit NCHW/NHWC; F32/F16/I8/U8/I32 bit-preserving movement |
| RotaryEmbedding | Standard ONNX position-free X/cos/sin, matching F32/F16, static rank3/rank4, split/interleaved prefix and copied suffix; position_ids and Microsoft four-input schema remain unsupported |
| Softmax | FP32/FP16 `pd_op.softmax` single-axis reduction; NC/CN kernels with worker-private FP32 workspace; quantized source graphs retain explicit Q/DQ |
| Attention | FP32/FP16 `pd_op.attention`, packed `[B,S,H*D]` or headed `[B,H,S,D]`, independent value width, four scales and optional broadcast additive mask; INT8 source graphs keep explicit Q/DQ and the shared FP16 closure policy |
| LayerNormalization | Primary Y only; FP32/FP16 suffix normalization shared directly by PIR/Default/TileCompiler, optional same-type beta, dense suffix-shaped gamma/beta (leading unit dimensions allowed); shared per-tensor INT8 QDQ uses external FP32 affine and independent input/output encodings |
| Gather | Constant INT32/INT64 logical scalar or positive static tensor indices, positive static data, non-scalar result; same-type opaque 1/2/4/8-byte data (I8/U8/F16/I32/F32/I64); negative indices normalized; scalar canonicalization retains zero-copy reshape |
| SEModule | FP32/FP16 and INT8 boundaries with promoted FP16 interior; NHWC GAP → FC → activation → FC → activation → broadcast Mul; each activation accepts relu/swish/sigmoid; shared prerun weights use FP32 16×8 or FP16 32×8 with explicit inner layout |
| Cast | 保持逻辑 shape，支持下表列出的 16 组已注册 SPE 转换 |
| Flatten / Reshape / Squeeze / Unsqueeze / Identity | 1/2/4/8 字节元素，保持位模式与元素总数；使用真实 pd_op view 属性，Identity 映射到 `pd_op.assign`；shape/axis 参数必须不可变 |
| Unary（28 种，见下表） | 全部 FP32/FP16；实际已导出的 12 种使用独立 INT8 Unary 候选 |
| Add / Sub / Mul / Div / Pow / PRelu | 全部 FP32/FP16；Add/Mul/PRelu 有独立 INT8 Binary 候选；Add/Sub/Mul/Div/Pow 的 INT32 与浮点统一使用 `SpineBinaryDispatch`，要求 lhs/rhs/output 同类型 |
| QuantizeLinear / DequantizeLinear | 不可变 F32/F16 scale，scalar/per-channel encoding；转换矩阵见下表，保留既有 U8 边界 |

FrontendOptimizer 已接入 Swish、Gelu、LayerNorm、Attention、SEModule、YoloDecode 六个复合融合 pass。Swish/Gelu 可由已有 unary 执行；SEModule、Attention 由独立 native OperatorItem 执行。LayerNorm、YoloDecode 已有 native OperatorItem。YoloDecode 消费共享前端融合的六输入 `pd_op.yolo_decode`，复用现有 whole-operator Prepare/Forward，支持一致的 FP32/FP16 输入输出；不开放旧五输入 custom ONNX schema。

Default resolves `Gelu` by operation type independently of domain, including
standard, Microsoft and custom-domain sources. It uses the existing unary
FP32/FP16 and shared INT8 QDQ contracts, with the same approximation attributes
and arithmetic as standard Gelu. Source validation, backend capability and
frontend built-in lookup share this boundary. FullOperator plugins retain their
original exact domain-qualified lookup and precedence; Legacy, TileCompiler and
all other operation-domain boundaries are unchanged.

Default value reductions decode actual immutable axes bytes during import; they do not
invoke SpineGraphTransformer. A known logical rank permits dynamic extents, while
unknown rank and runtime axes are declined. Full reductions preserve rank-zero
results. TileCompiler retains its positive-static rank<=4, consecutive-axis,
non-scalar Mean admission. Adjacent same-kind Mean/Max pairs may fuse with
axis remapping after dropped dimensions, provided the first result has one use
and is not exported. The merged axes must remain consecutive for shared
TileCompiler compatibility; QDQ and intervening operations remain boundaries.
Floating Mean association may change within ordinary dtype tolerances.
SE matching supports complete INT8 boundaries by promoting the recognized interior to FP16; adjacent reduction itself does not cross QDQ.

Default LayerNorm accepts independently pitched runtime gamma/beta, with a
contiguous final axis and the same normalized suffix shape contract. It gathers
noncompact affine values into planned per-worker scratch once per invocation;
compact affine inputs use their original addresses.

Default LayerNorm consumes canonical `pd_op.layer_norm` with `axis` identifying
the complete normalized suffix. Import preserves the original rank and axis;
shape inference preserves unresolved dimensions without synthetic flattening.
Execution computes C from the checked suffix product and partitions independent
prefix rows. Rank one and axis zero produce one normalization row. Gamma and
optional beta cover the logical suffix with optional singleton prefix dimensions;
unrelated equal-size vectors and additional affine broadcasts are not admitted.
Existing non-last single-axis decomposition fusion uses explicit transpose,
suffix LayerNorm and inverse transpose. Materialized mean/inverse-standard-
deviation outputs remain unsupported.
`epsilon` is finite and nonnegative; exporter `stash_type=0/1` is accepted under
the existing shared arithmetic policy. Floating paths reuse scalar/RVV
`spe_layernorm_nc`; fused per-tensor INT8 composes DQ, FP16 normalization and Q
in the shared norm dispatch, with FP32 affine converted to FP16 in planned
worker scratch. The public `spe_layernorm_quantize_nc` ABI remains available to
TileCompiler. Compact floating LayerNorm retains multirow kernel calls and
worker-local affine compaction remains outside the row loop. Redispatch resolves
row/channel geometry and workspace without selecting a new kernel. Moment-variance arithmetic retains its
existing cancellation limits; see [kernel contract](okf-helper/references/nn.md#spe_layernorm_nc).

Default Gather preserves the native `pd_op.gather` consumer for unit vectors
and ND indices. The existing shared scalar-index rewrite may produce Slice and
Reshape; its internal copy path accepts eight-byte storage without widening
ONNX Slice/Split/Concat admission. Native Gather partitions contiguous output
stripes among workers and uses element strides with the existing scalar/RVV
extension kernel. No private index copy or output staging is introduced.
Runtime indices, empty geometry and scalar results remain declined.

Default Attention reuses the contrib whole-operator implementation with the
executor-selected architecture/VLEN. Default retains an embedded metadata-only POD context and
immutable kernel tuple; each invocation reads current OperatorItem bindings and
prefers sufficient worker TCM, otherwise borrowing externally planned packed
scratch. External score storage is bounded by one selected kernel query block.
The public contrib wrapper prepares one allocation containing metadata and
aligned worker scratch; Forward does not allocate or change metadata.
RotaryEmbedding uses the same ownership contract and geometry-based multirow
workspace planning. Positive resolved self-attention
geometry may change at redispatch without rebuilding kernel selection. Unequal
Q/KV head counts, cross-attention sequence lengths and raw INT8 Attention are
unsupported; no additional legacy ONNX Attention admission is enabled.

SE dispatch selects the existing reduction, matrix-vector, unary 2D and binary
2D artifacts once. Prerun owns the immutable weights/biases; OperatorItem-owned
invocation workspace holds worker-local pooled/gate and hidden vectors. Each worker processes
complete batches, so GAP always covers the full spatial plane. Packed FP16 MV uses
`[nc,kc,nb,kb]` on IME2/VLEN1024 targets, independently of compiled artifacts.
Other floating SE paths use `[nc,kc,kb,nb]`: FP32 NB=16, FP16 NB=32, both KB=8, with matching scalar references.
Both FCs validate the full prepared layout before selecting their kernels.
INT8 SE uses the same FP16 MV preparation. Its dispatch captures immutable
feature/gate/output encodings once, selects INT8-to-FP16 GAP, FP16 unary/MV,
FP16-to-INT8 gate Q and INT8 Multiply kernels. Redispatch changes geometry and
external workspace only. Independent positive byte pitches are honored for
feature and result; non-affine spatial rows accumulate completely before a
single mean scale/conversion. Intermediate activation QDQ is intentionally
omitted by the shared composite precision policy; parameter DQ is folded using
its actual encodings.

Softmax consumes the PIR single-axis contract (negative axis allowed), using NC
for contiguous distributions and CN for independent inner columns with full byte
row pitches. Redispatch changes geometry/workspace only. Existing scalar CN kernel
numerical limits are unchanged; this addition does not change legacy ONNX
opset-before-13 import semantics or introduce fused INT8 Softmax.

`FrontendOptimizer` delegates `RunPassesFrontendCommon` followed
by `RunPassesTargetSpecialization`. Static candidates may become
`conv1d_im2col_mmt4d`, `conv2d_im2col_mmt4d`, `conv3d_im2col_mmt4d`,
`conv2d_expand_im2col_mmt4d`, `conv1d_direct`, `conv2d_direct`, `conv2d_dw`,
`matmul_mmt4d_constant`, runtime `matmul_mmt4d` and the specialized Pool2D operations. Each has a native
consumer for its declared packed layout. Conv specialization derives IC/OC/reduction geometry from known weights and
groups, allowing symbolic input declarations; actual IC must match on first
binding and redispatch. MatMul similarly derives K/N from constant RHS and
allows symbolic M/K declarations, validating actual K against the RHS. Semantic dense dispatches with hidden
preparation have been removed. Shared no-output-Q Conv QDQ fusion admits all three spatial ranks with INT8
precision and FP32/default or FP16 output, using MMT4D DEQUANT with FP32
bias/scale. K1 keeps its legacy 8x16x8 INT8 block and supports FP16/FP32 real output through IME1 DEQUANT. K3 uses its 16x32x16 DEQUANT block for both real output types. With an output Q,
Conv1D/Conv3D use the same validated Conv binder, preserving INT8 arithmetic
when constant encodings and accumulator bounds are supported; otherwise their
explicit Q/DQ remains. Unknown reduction dimensions remain outside native
fixed-kernel admission. Direct1D has a separate NWC/NCW algorithm and grouped
`[G,NC,KC,KW,NB,KB]` weight preparation. K1 static INT8 KW3/5/7/11 S1D1 reuses
the existing 1xKW Direct2D kernel. K3 INT8-to-FP32 KW3/7/11 S1 D1/3/5 uses the
existing Direct1D kernel with dilation-residue packing. FP32/FP16 input and
other Direct1D combinations remain MMT4D. TileCompiler downstream rank-one
code generation is not implemented; these rank-one algorithms execute in
Default after shared frontend optimization and Stage2 specialization.

The same Stage2 pipeline performs transpose normalization and epilogue fusion.
Expanded convolution consumes the prepared expanded weight and the physical
C4 output of `permute_expand_single_axis`; the native consumer does not repeat
expansion. Expanded blocking follows the same target rule: K1 uses 8x16x8,
K3 uses 16x32x16 (32x32x16 for eligible HP). Width is aligned to KB/C4:
K1 keeps a 6-wide kernel, while K3 expands it to 8. Common-core weight packing
supports both NB16/KB8 and NB32/KB16. Requantization also has a dedicated scalar/RVV dispatch. The older
standalone semantic ConvExpand/activation/transpose pass APIs remain available,
but Default no longer selects a private sequence of them.

`module_init` contains precomputable OperatorItems and runs once inside
KernelDispatch using scalar/RVV, one worker and no TCM. Runtime items consume its immutable
persistent results. KernelDispatch plans prerun storage; KernelReDispatch plans
runtime storage groups, preanalyzed once after CompileProgram, with lifetime reuse in aligned 8 MiB arenas; oversized
values own separate blocks. Reshape/Flatten/Squeeze/Unsqueeze/Assign share
storage only when physical chunks admit the view and its final axis remains
contiguous; otherwise they materialize. Each alias retains its own shape and
byte strides, and allocation sizes cover physical spans. Explicit
copies preserve readonly roots and independent caller outputs. Graph ports
are excluded; BindRuntimeBuffers publishes caller and alias-root addresses into shared memrefs
before workers run. Preparation supports copy, constant_fill, full_int_array,
Conv/MatMul packing, col_sum, col_scale and two-output colsum_colscale_hp, plus
registered ordinary constant operations such as Cast, DQ and Concat.
ConvTranspose adds rank-specific packed preparation and a shared native ND runtime dispatch. Prepared
outputs are excluded from the runtime memory plan; explicit runtime copies handle
exported constants while ordinary outputs retain direct caller binding.

Default local1D/2D/3D execution uses C-contiguous NWC/NHWC/NDHWC storage and real rank-specific PIR operations. The shared frontend supports independent per-axis kernels, strides and dilations, asymmetric explicit padding, VALID/SAME_UPPER/SAME_LOWER, ceil mode and include/exclude-pad averages, including symbolic dimensions. Stage2 retains six local operand slots and immutable scalar encoding parameters. The shared ND fallback handles all three local ranks with the selected scalar/RVV valid-tap extension kernels, including static INT8 average with independent per-tensor encodings. Only actual input samples enter the pointer table; the explicit divisor counts valid samples or samples inside the declared padded domain. Ceil-only positions beyond declared padding do not enlarge the divisor. Floating max preserves negative infinity; signed INT8 max preserves input encoding and uses an explicit conversion when the requested output encoding differs. Average rejects a zero divisor before runtime workers launch. Legacy Default and global execution are unchanged. TileCompiler rejects local ranks other than four in its own backend support check; shared node capability remains rank-independent.

Local Pool2D retains its existing row-table eligibility, kernels and schedule;
other geometry uses the shared ND fallback. Scheduling partitions batch/leading
output rows before width and channel blocks. Within a fully valid window run,
ND constructs its externally planned tap table once and slides those pointers
along the final spatial axis. Boundary windows rebuild valid pointers and the
exact declared-padding divisor. No public runtime-tap kernel or Run heap
allocation is used by this fallback. Global pooling independently reduces the
checked spatial product through the existing NC extension ABI.
All spatial paths require an explicit channels-last layout; importer options
and the `com.ms.internal.nhwc` domain determine `data_format`, with the domain
taking precedence. Whole-graph inputs and outputs remain completely compact.
Internal values may have independent positive element-aligned W/H/D/B byte
pitches, each covering the full physical inner span; final C elements remain
contiguous. Dispatch consumes actual source and destination layouts, preserving
holes. Unit axes normalize their unused pitches; empty tensors access no
storage. Forward first/final-axis Split/Concat may introduce offset views or
backwards producer placement; immutable/external ownership conflicts, repeated
producer destinations, unrepresentable views, unsupported middle axes and unsafe
live-version overlaps retain copies. Whole-graph ports stay compact and distinct.
An owner lives from its earliest member producer through its latest reader.
Dynamic redispatch resolves fixed recipes without changing admission. Predict
rebinds external roots/dependents only and rejects input/output overlap with
cached runtime/prerun owned block capacities before launch; internal layouts and
compact/run geometry are cached. This adds no implicit channels-first staging or automatic padding
policy.
Worker-private workspace is externally planned, with TCM used only when capacity
and alignment suffice. Same-shape Unary/QDQ and copy-mode Concat batch
physical rectangles without crossing worker, encoding or outer-pitch boundaries.
Noncompact Requantize uses bounded byte gather/scatter around the original flat
rows=1 conversion; the legacy signed RVV four-row FP16 mode remains unselected.

Pool native dispatch validates dilation, ceil tails, asymmetric padding and
VALID/SAME padding; extra ceil tail positions are outside declared padding.
For padded 2D `count_include_pad=0`, FP32/FP16/static INT8 Default kernels divide
by valid taps. EP admission grants this case only to the exclusively Default
route; enabling the debug flag with a competing compiler backend does not
extend its capability. Existing row-table AveragePool kernels and scheduling are unchanged.
Shared inference handles ceil mode and dilation for concrete and symbolic
geometry. Local window operators keep their true spatial rank in the registered Item.
Global names do not encode spatial rank. Shared shape inference and native
execution accept ranks 3/4/5 and reduce the complete spatial product; the
TileCompiler lowering boundary remains rank four. SpineGraph import directly
selects the concrete local/global average/max type; rank and kind do not
require concrete extents. Stage2 adds scheduling and preparation to the same
type, without a generic Pool intermediate. Window-to-global conversion requires proven spatial
coverage, independently of symbolic batch/channel dimensions. Padding policy
remains immutable and runtime geometry resolves SAME/VALID/EXPLICIT pads. With
symbolic C, the optional pad operand is empty. ND fallback kernels need no pad
vector; tap tables use external workspace without rerunning prerun. Floating
and static INT8 average support ceil and non-square geometry through this fallback.
TileCompiler lowering still rejects ceil mode.

The shared identity cleanup removes a local one-point, unit-stride, zero-pad
pool only after validating its complete shape/type and semantic attributes.
A bound INT8 pool becomes an explicit five-operand requantization, retaining
both input and output encodings; equal output shape alone never proves identity.

Adaptive pooling, nonzero storage_order and additional unsupported encoding/activation forms remain
outside native coverage.

Constant-RHS MatMul/Gemm consumes the shared `matmul_mmt4d_constant`
packed-weight contract, including INT8. Its ReDispatch changes M while K/N
remain tied to immutable weights. Runtime-RHS MatMul uses independent
`spine_compute_matmul_mmt4d.cc`: both operands are read and packed on every
Predict. Rank >=2 batch axes broadcast right-aligned, including either operand,
unequal ranks and cross-singleton dimensions. FP32/FP16 and fixed per-tensor
INT8 output are supported; native INT8 fusion requires F32 real-domain Q/DQ
and supports nonzero zero points on both inputs. Padded-K row and column
corrections cancel both zero points. FP16 Q/DQ retains explicit floating
rounding; per-channel asymmetric encodings and real-output integer MatMul are
not added. Transposed matrix axes are supported by the canonical flags.
Runtime geometry may change M/N/K and batch extents; kernel selection, dtype,
blocks, transpose flags and immutable encodings remain fixed. Workspace,
including pack tiles and complete padding rows, belongs to the executor.
TileCompiler retains its floating-only, equal-rank/equal-batch runtime consumer.
Floating Gemm with column bias uses the shared `ADD_BIAS_MINMAXCLIP` artifact
with unbounded clip operands, including K1 FP32/FP16; it does not require a
bias-only kernel or apply a ReLU.

View 在形状验证后按 worker 复制连续元素；精确相同的输入输出地址无需复制，部分重叠会拒绝，空张量可使用空地址。`pd_op.flatten` 使用闭区间 `start_axis/stop_axis`；ONNX Flatten 的两个维度乘积由 importer 展开成最多两次区间 Flatten，必要时插入 Unsqueeze。Squeeze/Unsqueeze 使用 `axis`，支持合法负轴、逻辑标量和动态维度；不允许重复轴，Squeeze 指定的轴在执行时必须为 1。Identity 使用现有 `pd_op.assign`，共享清理可将其折叠，独立图输出由外部端口物化保证。

Default Flatten admission and import share logical rank/axis validation.
Unknown rank is not admitted; known rank with symbolic extents remains supported.
Axis is an integer in `[-rank, rank]`, and a declared scalar accepts axis0 only.


Reshape 支持零维复制、单个 `-1` 推导及 `allowzero`。不可变 INT32/INT64 shape/axis 向量在初始化读取为调度元数据，导入时尽量折为规范属性；runtime shape/axis 向量不支持。常量 view 进入既有 prerun 序列，tensor payload 仍由外部 persistent memory 持有。

Cast 在初始化固定 kernel，redispatch 只更新元素数和 worker 划分，支持以下转换：

| 输入 | 输出 |
|---|---|
| UINT8 | FP32、INT32、INT64 |
| INT32 | FP32、UINT8、INT64 |
| INT64 | FP32、FP16、UINT8、INT32 |
| FP32 | FP16、INT32、INT64 |
| FP16 | FP32、INT32、INT64 |

Cast 只绑定扩展 2D 的精确实例表；INT32→FP16 没有对应实例，继续明确拒绝。INT64→FP16 使用扩展 scalar kernel，RVV 请求回退 scalar。未增加 Cast 转换类型。

Conv algorithm selection belongs to shared specialization and its published
kernel capabilities. Runtime items consume the selected Direct, depthwise or
ND MMT4D algorithm without repacking. Kernels/blocks are selected once and
redispatch changes spatial geometry and scheduling only. Unsupported Direct
geometry stays on the general matrix route. Weight packing, column corrections,
scale conversion and HP bias conversion are explicit scalar/RVV prerun ops;
there is no private semantic Conv Prepare implementation.
Ordinary Conv, expanded Conv and constant MatMul have independent dispatches.
Ordinary Conv chooses shared outloop im2col for repeated N consumption and MN
inloop otherwise. Its shared matrix is invocation workspace, with disjoint
producers and an all-worker barrier before GEMM. Expanded Conv remains INT8
with fused im2col-pack in MN; it does not share the ordinary im2col matrix.
Direct2D covers legacy K1 INT8 3x3 S1/S2 (INT8 or FP32 output), and K3 FP16 or
INT8 3x3 S1/S2 and INT8 7x7 S2, all with dilation1. Two-dimensional 5x5 S1
temporarily uses ordinary MMT4D in legacy DefaultImpl and shared Stage2
specialization (Default/TileCompiler); its Direct kernel exports remain
available. Rank-one K1 KW5 S1 remains eligible for Direct1D.
FP32 input uses MMT4D. Direct epilogues use FP32 bias
and scale; unsupported output dtypes/epilogues are not inferred from input dtype.


INT8 Conv 复用原 SPE 整数累加和量化 epilogue。激活/输出使用 per-tensor 编码，权重使用 scalar 编码或沿输出通道的对称 per-channel 编码；权重、scale、zero point 和 bias 需要不可变。DQ-only 保留 F32/F16 输出类型，requant 路线保留 I8 输出和 scale/zero-point 槽。F16 输出使用目标对应的 DEQUANT artifact：256-bit IME1 为 8x16x8，1024-bit IME2 为 16x32x16；bias/scale 保持 FP32，写回前仅收窄一次。I8 requant 准入按实际常量权重检查 epilogue 的 INT32 转换范围，避免饱和前溢出；前端与运行时使用相同边界。unsigned、blocked、动态量化以及 runtime encoding 不在这次 Conv 准入范围。旧版 QuantizeLinear 的 scale 还须满足 SPE float reciprocal 可表示的要求；显式 FP16 除法要求 scale 转 FP16 后有限且为正。

Unary 完整迁移旧 `spine_unary.cc` 的注册表：

| FP32/FP16 Unary | 原生 INT8 候选 |
|---|---|
| Relu、LeakyRelu、HardSigmoid、HardSwish、Sigmoid、Swish、Gelu、Elu、Clip、Abs、Erf、Tanh | 是 |
| Celu、Selu、Sqrt、RSqrt、Neg、Log、Reciprocal、Softplus、Softsign、Sin、Cos、Tan、Sinh、Cosh、Floor、Ceil | 无对应量化 artifact，保留显式 Q/DQ 和浮点计算 |

alpha/beta/gamma 默认值及自定义参数、Gelu none/tanh 模式均保留。Default 浮点 Gelu `none` 显式使用 SPE mode 0 的 erf 路径，`tanh` 选择 GeluTanh；F32 实域的原生量化 Gelu/Sigmoid/Swish 继续使用 mode 1 的查表实现，与 TileCompiler 的精度策略一致；F16 实域遵循浮点 kernel 的模式并保留半精度舍入。Clip 可选 min/max 输入为动态时按当前地址读取，为常量时在初始化读取标量配置，Run 跳过常量读取与固定区间处理；`min > max` 按 ONNX 的常量 max 区间归一化后调用 SPE，不从 worker 抛出数值检查异常。Celu 使用扩展 2D scalar 的 F32/F16 实例。Binary 保留广播计算；`pd_op.prelu` 始终要求 slope 单向广播到 X，输出不得扩大 X，源 domain/opset 不改变已导入算子的语义。

普通 Binary 统一为 `SpineBinaryDispatch`（`Name() == "binary"`），要求 lhs/rhs/output 同 dtype；INT64 仍保留现有精度限制。浮点/INT32 与 INT8 的扩展 2D kernel 均在初始化时选定；redispatch 只更新行列广播与线程调度。shape 可以在同形状、左标量、右标量间变化，算子种类、dtype、arch 和量化编码保持不变。

INT8 pointwise 分别位于 `spine_compute_binary_int8_impl` 和 `spine_compute_unary_int8_impl`。Default 的全部 28 类 Unary 和 6 类 Binary（Add/Sub/Mul/Div/Pow/PRelu）均支持合法 QDQ 融合，包括多轴广播、左右标量及非零 zero point。融合使用不可变的逐张量 F32/F16 scale / I8 zero point，`compute_dtype` 保留源 F32/F16 中间计算域。F16 scale 校验完成后精确提升为独立 F32 initializer，规范运行时编码 ABI 仍为 F32/I8；原 DQ 观察分支不变。浮点形式保留实际输入，INT8 形式统一为 Unary 五槽、Binary 八槽。

F32 实域在派发初始化时优先选择已注册且编码安全的量化 2D kernel；缺少 kernel 或超出 native 固定点范围时走 F32 bridge。F16 实域始终按块执行 DQ → FP16 算子 → Q，分别保留 DQ 和算子输出的半精度舍入，不使用省略这些舍入的原生 INT8 shortcut。bridge 使用现有 scalar/RVV 2D kernel，每个 worker 优先使用 TCM，容量不足时使用外部规划的有界 workspace。Unary 使用两个、Binary 使用三个独立对齐的缓冲，按源计算域分配 2/4 字节元素；不保存私有 tensor、不重新绑定输入输出、不生成整张量浮点中间结果。ReDispatch 只调整形状、广播与 scratch 调度；量化常量和 kernel 选择不变。TileCompiler 仍仅接收其原有 F32 实域 QDQ 集合。

Default 与 TileCompiler 的融合清单独立维护。TileCompiler 当前仅融合 Unary 的 Clip/Swish/HardSwish/Gelu 和 Binary 的 Add/Mul，并保留其 native 编码限制；其他算子维持显式 QDQ，不因公共 schema 扩展而自动准入。Clip 的常量 bounds 先规范为实数 min/max 属性；动态 bounds Clip 仍保留显式 QDQ。同编码 Conv+Clip 可由共享 Stage2 activation fusion 合并 min/max。Gelu 保留 none/tanh 语义，Celu/Selu 保留其参数，Softplus 非默认 beta/threshold 不会被静默忽略。已被其他消费者或图输出观察的浮点 DQ 值继续保留。

| Q/DQ 输入 → 输出 | 执行方式 |
|---|---|
| FP32 → INT8 / UINT8 | 扩展 2D 量化，在输出零点平移前舍入 |
| FP16 → INT8 / UINT8 | 扩展 2D 直接读取 FP16，使用 FP32 scale，无中间 tensor |
| INT8 / UINT8 / INT16 / INT32 → FP32 | 对应已注册的扩展 2D dequantize |
| INT8 / UINT8 → FP16 | 扩展 2D DQ 使用 FP32 scale/math 后一次窄化；UINT8 使用 scalar fallback |
| INT16 / INT32 → FP16 | 无已注册直接 kernel，明确拒绝，不补手工转换 |

Quantize 和 Dequantize 分别由 `spine_compute_quantize_impl.cc` 与 `spine_compute_dequantize_impl.cc` 实现，独立 factory/dispatch，Item 入口统一放在 `spine_quantize_linear.cc`；共用 helper 只描述编码元数据，Run 不再判断量化方向。逐通道编码沿连续区段调用相同的 2D kernel。既有 UINT8 边界及省略 zero point 的行为保留。

编码支持 F32/F16 scale 和与整数存储宽度一致的 zero point；隐式 INT16 DQ 零点由 importer 创建为 2 字节整数。

ND INT8 HP epilogue 遵循已有 disable_float16_epilogue 配置、逐通道 scale 安全准入和对称权重约束；folded bias 超出 FP16 范围时在共享 Stage2 选择普通 epilogue 及对应分块。Preparation 仅选 scalar/RVV kernel，prerun 使用单 worker 且不使用 TCM；运行阶段的 IME、TCM 能力不受此限制。

通用实现保留跨 batch M 调度、M/N 线程划分、MN/NM 顺序、TCM 放置、缓存及 DDR 回退；跨 batch im2col 按边界分段，1×1 直接打包输入。pack 的尾块使用完整、对齐的零行，满足 IME2 的 K 行读取契约。Direct 使用独立权重格式和滑窗/slide 准备、TCM 预算与 DDR 回退。通用 Reduce 算子等其它专用路线、ConvWithBinary、插件和 EPC 导出仍未迁入；不宣称完整覆盖旧后端或性能持平。

Expanded Conv consumes the external C4 transport output and expanded packed
weight; it does not reproduce either preparation. Its tile budget uses output
pixels before rounding to complete rows. Complete MB tiles pack directly from
the current image; partial MB tiles use initialized guard rows in external
workspace. A and epilogue TCM placement use their actual padded sizes.
IME1 INT8 k3s2 Direct2D retains compact logical row pitches and a KC-derived
terminal guard (at least the legacy 4 KiB), counted in TCM and DDR allocation;
other Direct contracts keep their existing physical tail panels.
The explicit pad operand covers
the full aligned K row read by IME2 tail packing.

Permute 在初始化固定选择 DDR 与 TCM kernel，redispatch 仅更新几何和调度。Redispatch 通过物理 reshape 证明可折叠的矩阵轴，分别缓存输入/输出的行与 batch 字节步幅；带 pitch 的矩阵仍使用原生二维 DDR/TCM 路径，无法折叠的任意间隙保留坐标复制回退。矩阵路径保留 batch 优先与缓存行划分，通用路径使用 memcpy2d；A100 使用三个 128-byte tile 缓冲区，实际 TCM 不足时以相同 tile 所有权回退 DDR。各 worker 写入互不重叠，非 copy-only 的重叠输入输出明确拒绝。

initializer 的 dtype、逻辑 shape 和 payload 仍严格校验。ONNX rank-0 声明按逻辑标量验证并导入；旧 SpineTensor 的 `{1}` backing 不会把它改成 rank-1，也不会使真正的 `[1]` initializer 绕过 shape 检查。

Initializer context and Default persistent memory own all constant payloads.
OperatorItem keeps stable input/output lists of pointers to these descriptors.
ComputeDispatch receives those same lists, caches validated internal physical
layouts at redispatch and reads current base pointers at Run. OperatorItem does
not stage or rebind data. No per-item payload snapshot or private prepack buffer
exists. ComputeDispatch exposes only
WorkspaceBytes, ReDispatch and Run after construction. Constants cannot be
rebound or resized; shape redispatch retains the same prerun outputs and never
reruns or recaches preparation. Standalone item callers must retain the external
owner for the entire invocation lifetime.

子图普通动态输入直接引用外部 buffer，产生的输出直接绑定调用方 buffer 并由算子写入，不分配输出 arena、不在子图结束时复制。布局转换由显式 PIR 算子处理。常量输出、输入转发或多个外部端口共享同一 SSA 值时，通过显式 `pd_op.copy` 给外部端口建立独立写入；这类算子语义上的结果物化不属于严格零复制，Predict 不另做隐式复制。所有实际输出目标都进行重叠检查；与其它活跃输入/输出/常量冲突时，在提交 worker 前拒绝。

当前沿用既有 Executor 生命周期，线程数变化需要重新准备 dispatch，未经 redispatch 的变化在宿主侧拒绝。旧 axis/broadcast schema 和 INT64 普通算术明确拒绝。

新增 Pool/Cast/View/MatMul 的定向单元验证不代表完整模型、K3 硬件或相对 DefaultImpl 的性能验证已完成；该支持表不承诺整模性能持平。

### Default Resize dimension mapping

ONNX Resize maps by rank to `pd_op.resize1d` (NWC), `pd_op.resize2d` (NHWC),
or `pd_op.resize3d` (NDHWC). Default supports nearest and linear interpolation
for static integral spatial upsampling with constant full-rank FP32 scales,
unchanged batch/channels, asymmetric/half_pixel coordinates and
floor/round_prefer_floor nearest rounding. Nearest may transport QDQ; linear
retains real-domain QDQ. Sizes input, dynamic scales, fractional/downsampling,
antialias and axes subsets remain unsupported. TileCompiler admits and lowers
only 2D. [Kernel and view contract](okf-helper/references/resize.md).

### Default YOLO decode

The shared frontend fuses complete DFL decode graphs into `pd_op.yolo_decode`.
Default executes this six-input operation through its own OperatorItem/Dispatch
and the existing contrib whole-operator implementation. Raw input may declare
NCW or NWC; output remains NCW. Projection, independent broadcast offsets, divisor
and scale remain tensor operands; runtime operands are read from the current
invocation and constants remain executor-owned. All tensors share FP32 or FP16
and positive static geometry. Fusion accepts source divisors shaped `[]` or
`[1]`; a scalar gets a local zero-copy reshape to the canonical `[1]` operand,
without changing other consumers or the live divisor value.
The adapter prepares only geometry/kernel metadata,
uses the real Spert worker partition and shared buffer, and adds no tensor copy
or dispatch workspace. The existing frontend fusion emits NCW; the optional
layout rewrite remains disabled. The legacy five-input custom ONNX entry is
unchanged. [Complete operator contract](tile_compiler/operator_call.md#yolo-decode-前端契约).


Default Mean/Sum bind five immutable operands after QDQ fusion: payload,
input scale/zero and output scale/zero. They accumulate the complete integer
domain before one final real scaling/RNE/saturation; arbitrary positive byte
layouts and nonconsecutive axes use external gather workspace. This changes
floating association, so boundary rounding may differ by a code. Raw INT8
Mean/Sum without encoding operands are not admitted. Max selects an INT8 input
code directly and has no quantization operands. Default transports per-tensor
F32 DQ through Max; changed output encoding stays a separate requantize. F16 DQ
is retained because the F32 round-trip proof does not authorize half rounding.
TileCompiler's reduction QDQ capability set is unchanged.

LogSoftmax before opset 13 imports as `reshape(shape=[0, ..., -1])`,
`log_softmax(axis=-1)`, and a reshape restoring the original shape. The prefix
axes remain independent rows. Static shapes use an immutable restoration
attribute; dynamic shapes use `pd_op.shape64` on the original input. Shape64
writes ordinary I64 runtime metadata, while shape inference and redispatch
obtain its source dimensions without reading an unexecuted tensor buffer.
Both backends see only the standard single-axis LogSoftmax contract. Default
uses the generic byte-stride view planner for the surrounding reshapes,
including zero-copy aliases when their physical mappings agree. Other reshape
parameters remain immutable.

### Default RMS and spatial normalization

Default executes `RMSNormalization`, `SimplifiedLayerNormalization`,
`SkipSimplifiedLayerNormalization` (`com.microsoft`), `InstanceNormalization`
and `GroupNormalization` with FP32/FP16 tensors and FP32 statistics
(`stash_type=1`). RMS and Simplified normalize the complete suffix selected by
`axis`; scale may broadcast into that shape. Their scale/output dtype may differ
from the input dtype. SkipSimplified supports rank-two/rank-three data, a
broadcastable residual input, optional hidden-channel bias, optional FP32 mean
(zero) and inverse RMS, and an optional residual-sum output. Optional output
positions remain stable even when the statistics are omitted.

RMS, Instance and Group have exactly one Y result and do not carry an
`output_mask` attribute. Simplified alone may return inverse RMS; SkipSimplified
retains its optional statistics/residual results. Their OperatorItems share
`src/backend/default/spine_norm.cc`; one templated dispatch in
`src/backend/default/impl/spine_compute_norm_impl.cc` uses compile-time norm
policies for geometry, operand slots, optional outputs and kernel adaptation.
Public floating kernel entry points remain distinct, backed by shared typed
row/statistics/affine implementations. Numeric policies preserve each norm's
variance formula and FP16 rounding boundaries.

Instance/Group use an explicit channel axis derived from the source layout;
standard ONNX channel-first GroupNormalization is not assumed to have undergone
ORT's NHWC conversion. Group opset 18/20 affine is per group and preserves the
input-dtype function intermediates; opset 21+ affine is per channel and casts
FP32 normalized values to the input type before affine. Other stash types are
not admitted. Additive scalar/RVV spatial entries consume independent positive
input/output spatial/channel byte pitches with compact C/G affine. Default proves
constant spatial pitch for each operand, partitions complete N*G regions and uses
checked per-worker channel-statistic scratch. Noncoalescible ND views retain
activation staging/scattering while keeping affine compact. NHWC Instance vectors
channels and retains centered variance; NCHW vectors spatial samples. Changed
FP32 reduction order is validated with tolerances; version narrowing stays exact.
Suffix norms pass real row pitches and batch invariant-affine runs only when
skip/residual/statistics storage satisfies the existing dense ancillary ABI.
Runtime affine staging/casts are refreshed each Run and reused only within the
broadcast dependencies.

Default alone fuses per-tensor signed-I8 DQ → normalization → Q when auxiliary
statistics/residual outputs are unobserved. Affine remains in its floating SSA
domain, including runtime affine; FP16/F32 affine is accepted. Encodings may use
FP16/F32 initializer scales and are normalized to immutable FP32 scalars.
Computation follows I8 → FP16 → normalization with FP32 accumulation → FP16 → I8,
as for the existing quantized LayerNorm. The dispatch selects and invokes the
DQ, floating normalization and Q kernels; no dedicated quantized-normalization
wrapper kernel owns that sequence. Row buffers are externally planned, with
TCM used when the worker buffer fits and planned workspace otherwise. Skip
inputs retain independent scales and zero points. Observable auxiliary outputs keep the original floating
normalization and QDQ. These new operations have no TileCompiler lowering.

Default normalization admits a typed primary result with unknown ONNX rank
(for example a GroupNormalization-21 context function) and infers it from X.
Explicitly declared scalar/rank or conflicting static extents remain rejected;
dynamic compatible extents are accepted.
