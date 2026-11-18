# SpacemiT-EP 图优化 Pass 文档

## 概述

本文的 `SpineGraphTransformer` 仅在 `SPACEMIT_EP_IMPL_BACKEND=default_legacy` 的具体执行器中运行。Default 和 TileCompiler 各自通过共享 PIR 前端优化完整 SpineGraph；MLIR 使用其独立规范化及 lowering，不调用 legacy Transformer。

SpacemiT-EP 在编译阶段通过 `SpineGraphTransformer` 对子图执行一系列优化变换（Pass），以减少算子数量、消除冗余计算、简化量化路径。Each concrete backend owns its normalization: DefaultLegacy runs
`NormalizeLogSigmoid` and the complete `SpineGraphTransformer::Apply`;
TileCompiler runs its semantic normalization and constant-attribute helpers
before importing the complete graph. The EP does not choose graph-optimization
ownership or run backend partitioning. Default uses its shared PIR frontend.

Passes take `SpineGraph&` directly. Declared types and immutable initializer
payloads are owned by that graph; constant readers reject overridable graph-input
defaults. No original viewer or framework object is required. The importer
records `Source().has_activation_quant` before any rewrite, using the existing
QuantizeLinear / DynamicQuantizeLinear / DynamicQuantizeMatMul rule.
`DynamicQuantizationLeaglization` reads this fact so decomposing a composite
quantized node cannot incorrectly turn the model into a weight-only candidate.

`DynamicQuantizeLSTM` expands to DequantizeLinear, Transpose and LSTM inside
DefaultLegacy's `Apply()` and TileCompiler's local semantic normalization.
This does not extend a backend's declared execution capability. The rewrite
is idempotent for direct transformer users. Missing optional inputs and outputs remain empty
slots; structural graph validation checks only the tensors present in those slots.

`NormalizeLogSigmoid` replaces `Log(Sigmoid(x))` with `-Softplus(-x)` so a
stored FP16 probability cannot underflow before Log. It requires standard-domain,
attribute-free unary nodes, matching static positive shapes and FP16/FP32 types,
and a Sigmoid output with exactly one consumer that is not a graph output.
The final output tensor and its consumers retain their identities. Inserted
intermediates preserve declared type metadata and explicit operator versions.
This normalization applies equally to DefaultLegacy and EPC; it does not enable
DefaultLegacy's optimization pipeline for EPC. Numerical normalization permits
rounding and signed-zero changes: for example `Log(Sigmoid(+Inf))` becomes
`-0` rather than `+0`; it does not promise bitwise equivalence.


> **源文件**: `src/optimizer/spine_graph_transformer.cc`

LogSoftmax remains a semantic node in the DefaultLegacy graph. It is not
decomposed into Softmax followed by Log: storing an intermediate FP16
probability can underflow to zero even when the log probability is finite.
The DefaultLegacy operator calls the stable scalar extension kernel and retains
explicit Cast and QDQ boundaries.

---

## 执行顺序

| 序号 | Pass 名称 | 源文件 | 条件 |
|------|----------|--------|------|
| 1 | DecomposeDynamicQuantizeMatMul | `spine_decompose_dynamic_quantize_matmul.cc` | 无 |
| 2 | MatMulIntegerFusion | `spine_matmul_integer_fusion.cc` | 无 |
| 3 | CSELeaglization | `spine_graph_cse_leaglized.cc` | 无 |
| 4 | SwishFusion | `spine_swish_fusion.cc` | 无 |
| 5 | ActivationFusion | `spine_activation_fusion.cc` | 无 |
| 6 | SimplifyPool | `spine_simplify_pool.cc` | 无 |
| 7 | TransposeOptimization | `spine_transpose_optimization.cc` | 无 |
| Late DefaultLegacy stage | TransposeConvExpand | `spine_transpose_conv_expand.cc` | Within DefaultLegacy before kernel construction; complete DefaultLegacy-owned INT8 QDQ closure |
| 9 | ConvBinaryFusion | `spine_conv_add_fusion.cc` | **仅非 A100 架构** |
| 10 | DynamicQuantizationLeaglization | `spine_dynamic_quantization_leaglized.cc` | 无 |
| 11 | QLinearLeaglization | `spine_qlinear_leaglized.cc` | 无 |
| 12 | CastMovement | `spine_cast_movement.cc` | 无 |
| 13 | MatMulTransposeFusion | `spine_matmul_transpose_fusion.cc` | 无 |
| 14 | GatherMatMulOptimization | `spine_matmul_gather_fusion.cc` | 无 |
| 15 | TransposeMatMulOptimization | `spine_transposematmul_optimization.cc` | 无 |
| 16 | IdentityTransposeOptimization | `spine_transpose_optimization.cc` | 无 |
| 17 | RedundantQDQElimination | `spine_qdq_elimination.cc` | 无 |

---

## Pass 详细说明

### 1. DecomposeDynamicQuantizeMatMul

将 ONNX 的 `DynamicQuantizeMatMul` 复合算子**拆解**为 `DequantizeLinear`（权重反量化）+ 标准 `MatMul` 两个独立节点，以便后续 Pass 分别优化。

**变换示意**:
```
Before: DynamicQuantizeMatMul(A, B, B_scale, B_zero_point)
After:  B_fp = DequantizeLinear(B, B_scale, B_zero_point)
        Y = MatMul(A, B_fp)
```

---

### 2. MatMulIntegerFusion

识别 `MatMulInteger → Cast → Mul`（与 scale 相乘）的反量化模式链，将其融合为更高效的单个量化 MatMul 算子。

**变换示意**:
```
Before: Y_int = MatMulInteger(A, B)
        Y_fp  = Cast(Y_int, float)
        Y     = Mul(Y_fp, scale)
After:  Y = FusedMatMulInteger(A, B, scale)
```

---

### 3. CSELeaglization

**公共子表达式消除（Common Subexpression Elimination）**：迭代查找共享相同输入且属性相同的重复节点，将冗余节点的输出替换为已有等价节点的输出。最多迭代 10 轮直到无变化。

**变换示意**:
```
Before:       Input
             /     \
          Conv_1   Conv_2  （完全相同的参数）
            |        |
          Out_1    Out_2

After:        Input
                |
             Conv_1
             /    \
          Out_1   Out_2
```

---

### 4. SwishFusion

识别 `Sigmoid` + `Mul` 组成的 Swish 模式（或 `HardSigmoid` + `Mul` 组成的 HardSwish 模式），将其融合为单个 Swish/HardSwish 算子。也支持带 QDQ 节点的变体。

**变换示意**:
```
Before:   X ─→ Sigmoid(X) ─→ Mul(X, Sigmoid(X))
After:    X ─→ Swish(X)

Before:   X ─→ HardSigmoid(X) ─→ Mul(X, HardSigmoid(X))
After:    X ─→ HardSwish(X)
```

---

### 5. ActivationFusion

将 `Conv` / `Gemm` / `MatMul` / `ConvTranspose` 后紧跟的激活函数（`Relu`、`Clip`）融合为单个节点，减少算子调度开销。

**变换示意**:
```
Before:   Conv ─→ Relu
After:    Conv（with fused Relu）

Before:   Gemm ─→ Clip(min=0, max=6)
After:    Gemm（with fused Relu6）
```

---

### 6. SimplifyPool

预留的池化简化 Pass。当前为**空实现**（占位），未来可用于消除冗余池化操作。

---

### 7. TransposeOptimization

消除围绕单输入/单输出算子的**互逆 Transpose 对**。当 `Transpose(perm_a) → Op → Transpose(perm_b)` 中 perm_a 和 perm_b 互为逆排列时，直接去掉两个 Transpose。

**变换示意**:
```
Before:   Transpose(0,2,3,1) ─→ Gelu ─→ Transpose(0,3,1,2)
After:    Gelu
```

---

### 8. TransposeConvExpand

Runs after backend partitioning, through `ApplyDefaultBackendOptimizations`,
not in shared `Apply`. It introduces `TransposeExpand`/`ConvExpand` only when the
complete direct quantized fusion belongs to DefaultLegacy and the changed intermediate
storage is private. Constant encoding, raw weight and bias preparation contracts
are validated together with supported geometry. Other chains retain ordinary
Transpose/Conv semantics, including Tile-owned regions and float inputs without
the required DQ. `TransposeConvExpand` can be disabled through the existing pass
option. See [backend ownership](tile_compiler/qdq_lowering.md#backend-ownership-and-implementation-rewrites).

---

### 9. ConvBinaryFusion

将 1×1 Conv（stride=1, dilation=1, no padding, group=1）后的 binary `Add` 操作融合进 Conv 节点，消除额外的逐元素加法。

> **条件**: 仅在非 A100 架构上执行。

**变换示意**:
```
Before:   Conv(1x1) ─→ Add(bias)
After:    Conv(1x1, with bias)
```

---

### 10. DynamicQuantizationLeaglization

针对 QDQ 模型，在 `Conv` / `MatMul` / `Gemm` / `ConvTranspose` 的浮点输入前自动**插入** `DynamicQuantizeLinear` + `DequantizeLinear` 节点对，使未量化的激活输入也走动态量化路径。

**变换示意**:
```
Before:   X(fp32) ─→ Conv(quantized weights)
After:    X(fp32) ─→ DynamicQuantizeLinear ─→ DequantizeLinear ─→ Conv(quantized weights)
```

---

### 11. QLinearLeaglization

规范化 `DynamicQuantizeLinear` 节点的输出量化类型：将非 INT8 的 dtype 统一修改为 INT8，确保后续量化计算路径一致。

---

### 12. CastMovement

在图中移动 `Cast` 节点位置（涉及 fp16/fp32 之间的转换），以减少不必要的类型转换或将 Cast 推到更优位置，配合 Transpose 等算子一起优化。

---

### 13. MatMulTransposeFusion

将 `MatMul` / `MultiHeadMatMul` 周边的显式转置融合进算子属性，使用 `transA` / `transB` / `transC` 保存输入和输出的完整轴排列，减少后续 pass 需要处理的图形态。这些数组不是矩阵末两轴转置布尔参数。

---

### 14. GatherMatMulOptimization

识别 `Gather(axis=0) -> Reshape -> [Mul(scalar)] -> MultiHeadMatMul` 权重分支模式，将 axis=0 的 batch 重排折叠进 `MultiHeadMatMul` 的 PackB 路径，通过 `batch_index_map` 属性在打包权重时读取源 batch，移除显式 Gather。

**变换示意**:
```
Before:   W' = Gather(W, indices, axis=0)
          W'' = Reshape(W')
          Y = MultiHeadMatMul(X, W'')

After:    Y = MultiHeadMatMul(X, W, batch_index_map=indices)
```

---

### 15. TransposeMatMulOptimization

将 `MatMul` 输入端的 `Transpose` 吸收到 MatMul 的 `transA` / `transB` 属性中，消除显式 Transpose 节点，利用 MatMul 内置的转置语义。

`MatMul`、`Gemm`、`BatchGemm` 在内部 SpineGraph 中统一使用 INT 型 `transA` / `transB`（0/1）；PIR 使用同名 BOOL 属性。标准 ONNX `Gemm` 使用相同名称，导入和导出无需属性改名；SpineGraph 到 PIR 只转换属性类型。内部没有旧属性别名。

**变换示意**:
```
Before:   B_t = Transpose(B)
          Y   = MatMul(A, B_t)
After:    Y = MatMul(A, B, transB=true)
```

---

### 16. IdentityTransposeOptimization

移除已经退化为恒等映射的 `Transpose` 节点，或者清理前序 pass 吸收转置语义后遗留的无效 `Transpose`，减少无意义的数据布局变换。

---

### 17. RedundantQDQElimination

在图级别消除冗余的 `DequantizeLinear -> QuantizeLinear` 恒等对。该 pass 只处理 scale / zero-point 一致、且中间浮点张量未被旁路使用的保守场景，用于清理前序转置/MatMul 优化后留下的冗余 QDQ 节点。

**变换示意**:
```
Before:   X_int8 -> DequantizeLinear(s, zp) -> QuantizeLinear(s, zp) -> ...
After:    X_int8 -----------------------------------------------------> ...
```

### Default frontend migration

`FrontendOptimizer` reuses the six semantic composite fusion passes from the
TileCompiler profile (Swish, Gelu, LayerNorm, Attention, SE, YoloDecode), then
uses consumer-scoped QDQ, the independent transpose rewrite pass and constant
folding. Transpose normalization reuses TileCompiler's single-axis decomposition
and static byte-identical reshape rules, preserves output/source handles, and
keeps dynamic dimensions available for repeated shape inference. The migrated activation pass
stores adjacent floating Relu/constant Clip as dense-op attributes and preserves
explicit QDQ rounding boundaries. The migrated input-transpose ConvExpand pass
introduces only `pd_op.conv2d_expand`, retaining logical tensors, padding and
QDQ rather than the legacy TransposeExpand/packed-layout representation.
After binding, only symmetric INT8 candidates keep the dedicated expand
algorithm; unbound or asymmetric candidates return to ordinary Conv2D.
PermuteSingleAxis and INT8 Conv2DExpand have independent native dispatches;
physical staging/packing stays inside those implementations.
Graph output handles and live source provenance are maintained through each
phase. See `doc/tile_compiler/frontend_canonicalization.md` for admission,
ordering and native-execution limits.
