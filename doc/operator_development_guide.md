# SpacemiT-EP 算子开发指南

## 概述

在 SpacemiT-EP 中集成新的 ONNX 算子需要遵循 **四个步骤**：

1. **算子定义** — 定义算子结构、输入输出形状推导和属性解析
2. **算子实现** — 实现具体的计算内核（Kernel）
3. **算子注册** — 在算子管理器中注册，使 EP 能识别和调度
4. **单元测试** — 编写 GTest 用例验证正确性

> **参考规范**: 开发前请阅读 [ONNX 算子规范](https://onnx.ai/onnx/operators/index.html) 了解目标算子的最新 OpSet 定义。

---

## Step 1: 算子定义

### 工作目录

`src/backend/default_legacy/`，命名空间 `spacemit::operators`（`operator` 是 C++ 关键字）。

### 基类

所有算子继承自 `SpineOperator`（定义在 `src/backend/default_legacy/spine_operator.h`），需实现三个核心虚方法：

| 方法 | 说明 |
|------|------|
| `Compile()` | 初始化算子，解析 ONNX 属性，设置输入输出张量 |
| `ReCompile()` | 动态形状推导，根据输入形状计算输出形状 |
| `KernelDispatch()` | 创建并调度计算实现 |

### 代码模板

**头文件** `src/backend/default_legacy/spine_my_op.h`:

```cpp
// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineMyOpOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL
    explicit SpineMyOpOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineNode & node);
    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

  private:
    // 算子特定的成员变量（如属性值）
    int64_t my_attribute_ = 0;
};

}  // namespace spacemit::operators
```

**源文件** `src/backend/default_legacy/spine_my_op.cc`:

```cpp
// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_my_op.h"
#include "utils/node_helper.h"

namespace spacemit::operators {

SpineMyOpOperator::SpineMyOpOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineNode & node)
    : SpineOperator(subgraph_executor, node) {}

void SpineMyOpOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    // 1. 解析 ONNX 属性
    my_attribute_ = GetAttributes(GetNode(), "my_attr", (int64_t)0);

    // 2. 设置输入输出张量
    // ...
}

void SpineMyOpOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    // 根据输入形状推导输出形状
    // ...
}

void SpineMyOpOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    // 创建并绑定计算实现
    // ...
}

// 注册宏（必须在文件末尾）
ADD_SPINE_OPERATOR_IMPL(MyOp, SpineMyOpOperator)

}  // namespace spacemit::operators
```

### 参考文件

- **二元算子（推荐）**: `src/backend/default_legacy/spine_binary.h` / `.cc`
- **一元算子**: `src/backend/default_legacy/spine_cast.h` / `.cc`
- **基础模板**: `src/backend/default_legacy/example_spine_new_operator.h` / `.cc`

### 关键约束

- 所有算子的输入输出 Layout 均为 **NHWC 格式**
- 使用 `GetAttributes()` 解析 ONNX 属性
- 在文件末尾必须使用 `ADD_SPINE_OPERATOR_IMPL(OpName, ClassName)` 宏注册
- 同时在 `src/frontend/spacemit_op_manager.cc` 中新增该算子的头文件引用

---

## Step 2: 算子实现

### 工作目录

`src/backend/default_legacy/impl/`

MLIR / TileCompiler 的执行器、编译会话和运行时位于 `src/backend/mlir/`、
`src/backend/tile_compiler/`，命名空间为 `spacemit::backend`。它们直接派生公共执行器，
不创建 `SpineOperator` 或公共 compiled dispatch；本节的 legacy 接口仅属于 DefaultLegacy。

### 基类

计算实现继承自 `SpineComputeDispatch`（定义在 `src/backend/default_legacy/spine_compute_dispatch.h`）：

| 方法 | 说明 |
|------|------|
| `Support()` | 判断该实现是否支持当前算子和数据类型 |
| `Dispatch()` | 计算初始化参数（与动态 shape 无关） |
| `ReDispatch()` | 计算运行时参数（shape 变化时更新） |
| `operator()()` | 实际推理计算，接收 `SpineComputeContext` 进行多线程并行 |

### 代码模板

**头文件** `src/backend/default_legacy/impl/spine_compute_my_op_impl.h`:

```cpp
// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "backend/default_legacy/spine_compute_dispatch.h"

namespace spacemit::operators {

class SpineMyOpImpl : public SpineComputeDispatch {
  public:
    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * op) override;
    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * op) override;
    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * op) override;
    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

  private:
    // kernel 函数指针（数据类型无关的统一接口）
    void (*kernel_func_)(void * dst, const void * src, int64_t size) = nullptr;
};

}  // namespace spacemit::operators
```

### 关键约束

- **优先使用标量 C++ 代码实现**，如需 RISC-V Vector 优化需单独说明
- 使用模板或类型分发处理不同数据类型（float32, float16, int8 等）
- `float16` 使用 `_spe_fp16_` 类型表示
- `operator()` 中应调用与数据类型无关的 kernel 函数模板，kernel 函数指针使用 `void*` 传递参数，在 `SpineMyOpOperator::KernelDispatch()` 中赋值
- 通过 `SpineComputeContext` 获取线程信息进行分块计算

### 参考文件

- **二元算子**: `src/backend/default_legacy/impl/spine_compute_binary_impl.h` / `.cc`
- **一元算子**: `src/backend/default_legacy/impl/spine_compute_unary_impl.h` / `.cc`
- **类型转换**: `src/backend/default_legacy/impl/spine_compute_cast_impl.h` / `.cc`

---

## Step 3: 算子注册

### 工作文件

`src/frontend/spacemit_op_manager.cc`

### 注册方式

在 `SpineOpManager` 构造函数的 `ops_map_` 中添加注册：公共注册表只维护各后端的全集白名单，不接受 backend 参数。具体 backend 的支持边界在其 capability 中定义，由 `DoCompile` 在导入完整 `SpineGraph` 后检查；不支持时报告编译错误。

```cpp
ops_map_.emplace(
    std::make_pair("MyOp",
        std::unique_ptr<SpineNodeCapability>(
            new SpineNodeDefaultCapability(float_dtype))));
```

### Capability 选择指南

| Capability 类 | 适用算子 | 额外验证 |
|---------------|---------|----------|
| `SpineNodeDefaultCapability` | 通用算子（大多数情况） | 仅检查 dtype |
| `SpineConvNodeCapability` | 卷积类 | kernel/spatial 维度、group 等 |
| `SpineGemmNodeCapability` | GEMM/MatMul 类 | 矩阵维度验证 |
| `SpinePoolNodeCapability` | 池化类 | kernel/stride 验证 |
| `SpineReduceNodeCapability` | 归约类 | axes 验证 |
| `SpineResizeNodeCapability` | Resize | 模式/尺度验证 |
| `SpineTensorNodeCapability` | 张量操作 | 形状验证 |
| `SpineSoftmaxNodeCapability` | Softmax | axis 验证 |

### 常用数据类型集合

- `float_dtype`: `{ type_float32, type_float16 }`
- `full_dtype`: `{ type_float32, type_float16, type_int32, type_uint32, type_int8, type_uint8, type_bool }`

---

## Step 4: 单元测试

### 工作目录与执行目标

活跃数值测试位于 `test/backend/default/operator/<family>/`，编译到
`spacemit_ep_test_backend_default`。公共运行工具在同目录的
`operator_test_utils.h` / `.cc`，共享图构造器在 `test/common/`。
测试构造 ONNX 语义的 `SpineGraph`，通过 `RunGraph` / `RunGraphSequence`
调用完整单后端 executor，并与独立参考值比较。

- 二元算子参考 `test/backend/default/operator/pointwise/binary_test.cc`。
- 一元算子参考 `test/backend/default/operator/pointwise/unary_test.cc`。
- Resize 参考 `test/backend/default/operator/tensor/resize_test.cc`。
- 卷积参考 `test/backend/default/operator/convolution/conv_test.cc`。
- capability / workspace / memory plan 测试分别在
  `test/backend/default/capability/` 与 `test/backend/default/runtime/`。
- 共享 frontend 与 target specialization 的变换断言在
  `test/backend/tile_compiler/optimizer/`，归入
  `spacemit_ep_test_backend_tile_compiler`。
- contrib 和扩展内核的直接调用正确性分别在 `test/contrib_ops/` 与
  `test/spine_kernel_ext/`；性能测试归入 `test/benchmark/` 的对应目录。

旧 `test/unit_test/` 的 `SpineOptester`、plugin 测试和 DefaultLegacy 测试
仅保留源码，不参与编译；新增测试不得接入这些旧 harness。
分类、构建命令和筛选示例见 [test/README.md](../test/README.md)。

### 测试覆盖要求

- 覆盖所有支持的数据类型（float32, float16, int8 等）
- 覆盖边界情况和异常输入
- 实现参考计算逻辑用于结果验证
- 使用合适的误差容忍度（float32 一般 1e-5，float16 一般 1e-2）

---

## 文件命名规范

以算子 ONNX 名称 `MyOp` 为例：

| 文件类型 | 路径 | 命名 |
|---------|------|------|
| 算子定义 | `src/backend/default_legacy/` | `spine_my_op.h` / `spine_my_op.cc` |
| 算子实现 | `src/backend/default_legacy/impl/` | `spine_compute_my_op_impl.h` / `.cc` |
| 单元测试 | `test/backend/default/operator/<family>/` | `my_op_test.cc` |

**命名约定**:
- 文件名：小写 + 下划线（`spine_my_op.cc`）
- 类名：驼峰命名（`SpineMyOpOperator`）
- ONNX 名：保持原样（`MyOp`，用于注册宏）

---

## 构建系统

**无需修改 CMakeLists.txt**：

- `src/backend/default_legacy/CMakeLists.txt` 使用 `file(GLOB ...)` 自动包含所有 `spine_*.cc`
- legacy `test_ops` 测试暂不加入编译；已有 optimizer / kernel 测试按各自 target 管理
- 只需创建符合命名规范的文件即可自动被构建系统识别

编译后端由 `src/backend/CMakeLists.txt` 组装；TileCompiler 固定构建，MLIR 由
`SPACEMIT_EP_BUILD_WITH_MLIR` 控制。轻量 capability 查询不依赖执行器工厂。

---

## 开发清单

### 开发前

- [ ] 已阅读 [ONNX 官网](https://onnx.ai/onnx/operators/index.html) 关于该算子的最新 OpSet 说明
- [ ] 了解算子的输入输出规格、属性定义和计算逻辑
- [ ] 确定算子支持的数据类型范围

### 编码中

- [ ] 算子定义继承 `SpineOperator`，实现 `Compile()`、`ReCompile()`、`KernelDispatch()`
- [ ] 文件末尾使用 `ADD_SPINE_OPERATOR_IMPL` 宏注册
- [ ] 实现部分**仅**使用 C++ 标量代码（无 RISC-V Vector 指令）
- [ ] 在 `spacemit_op_manager.cc` 注册，选择合适的 Capability 和 dtype
- [ ] 所有 Layout 使用 NHWC 格式

### 测试

- [ ] 覆盖所有支持的数据类型
- [ ] 覆盖边界情况
- [ ] 实现参考计算逻辑
- [ ] 使用合适的误差容忍度

---

## 常见问题

**Q: 如何处理动态形状？**
在 `ReCompile()` 中实现形状推导逻辑，根据输入张量实际形状计算输出形状。

**Q: 如何支持多种数据类型？**
在实现类中使用模板或 switch-case 类型分发，参考 `spine_compute_binary_impl.cc`。

**Q: 如何获取 ONNX 属性？**
使用 `GetAttributes(GetNode(), "attr_name", default_value)` 辅助函数。

**Q: 如何进行多线程并行？**
在 `operator()` 中通过 `SpineComputeContext` 获取当前线程 ID 和总线程数，分块计算。

**Q: 如何调试算子？**
编写单元测试用 GTest 运行，配合 `SPACEMIT_EP_DUMP_TENSORS` 导出每层结果进行对比。

## Default 算子迁移

Default ConvTranspose uses rank-specific semantic, MMT4D and preparation items
for 1D/2D/3D, sharing the existing per-tap weight pack and public matrix/col2im/
finalize APIs. Constant operands remain module-init owned; runtime bias remains
runtime. See [the execution contract](tile_compiler/op_strategy.md#default-convtranspose-execution).


`src/backend/default/` 使用独立 `OperatorManager`，`SpineDefaultGraphExecutor` 直接接收完整 SpineGraph 并拥有编译与执行生命周期。SpineGraph 默认以 channel-last 导入共享前端，依次运行 `RunPassesFrontendCommon` 和 `RunPassesTargetSpecialization`。Default 直接消费专化与 init/forward 分离后的 PIR；TileCompiler 继续执行 grouping、tiling 和 codegen。静态条件不足的规则跳过相应专化，具体执行后端在自己的能力边界校验支持范围。

每个 PIR operation 保留一个 OperatorItem；可执行 item 拥有 ComputeDispatch，alias-only item 不创建数据 dispatch。这包括 `copy`、weight pack、bias/scale 转换等 prerun 操作。OperatorItem 源文件按算子族组织：Conv 及其 weight pack、column correction/scale 操作放在 `spine_convnd.cc`，MatMul 及其 weight pack 放在 `spine_matmul.cc`，Pool 放在 `spine_poolnd.cc`；Unary/Binary 也按家族归并。各具体 PIR op 保留独立 Item 类和工厂函数，`OperatorManager` 维持原有映射。单轴置换及其 expand 入口统一放在 `spine_permute_single_axis.cc`；Q/DQ/Requantize 入口统一放在 `spine_quantize_linear.cc`。添加算子前先核对共享前端的 domain、opset、属性、可选槽、shape 和布局语义；不能用私有语义 Conv dispatch 再次解释或打包共享算法 op。

`OperatorManager` 只注册真实 `pd_op.*` 名称；`OperatorItem::OpType()` 返回原始 IR 类型，不转换为 ONNX 名称。ONNX 到 PIR 的名称和属性转换只在 importer 完成；`source_domain` / `source_opset` 仅供诊断，不能改变已导入算子的分发。使用 SpineNode handle 的单测也必须提供相同的 `pd_op` 类型及属性。

Pool items live in `spine_poolnd.cc`: each of `pd_op.pool1d_max/avg`,
`pd_op.pool2d_max/avg`, `pd_op.pool3d_max/avg` and
`pd_op.poolnd_global_max/avg` has its own concrete Item. Import determines local
rank and reduction from the ONNX type and known input rank, even with symbolic
extents or ceil mode. No generic `pd_op.pool2d` is introduced. Local operations
retain six operand slots and global operations five; Stage2 adds `mb`/`nb` and
immutable padding/encoding preparation without changing their identity.

Pool algorithm policy lives in `spine_compute_pool_dispatch.cc`: it checks
row-table eligibility and chooses either the concrete2D factory or ND fallback.
`spine_compute_pool2d_impl.cc` owns typed kernel selection and the concrete
row-table dispatch; `spine_compute_poolnd_impl.cc` owns the shared local1D/2D/3D
fallback. Item factories and their calls remain in `spine_poolnd.cc`.

Pool2D preserves its row-table eligibility, kernels and scheduling. Geometry
outside that fast path, and local1D/3D, use the shared ND valid-tap dispatch.
Initialization selects scalar/RVV kernels; redispatch resolves geometry,
scheduling and workspace; Run reduces valid channel-stripe pointers with an
explicit average divisor. Scheduling splits batch/leading output rows first,
then width and channel blocks. Only scheduling projects leading axes into rows;
PIR identity and window coordinates retain their true rank. Fully interior
last-axis runs reuse one tap table and slide pointers between outputs; boundaries
rebuild their valid pointers and declared-pad divisor. The final output never
advances an unused pointer. Tables use externally planned per-worker workspace,
with worker-local TCM only when capacity and alignment permit. No old public
runtime-tap call, dispatch-owned preparation buffer or Run allocation remains in
this fallback. Global pooling keeps its separate dispatch and existing NC ABI.

Shared geometry/inference supports local ranks1/2/3 and symbolic extents. A
symbolic C never generates a negative-size padding constant. Redispatch leaves
immutable geometry policy and kernel choice unchanged. TileCompiler owns its
local-rank-four support guard and existing floor-mode lowering; identity/global
canonicalization remains conservative for the new local ranks.

OperatorItem 通过带类型标记的 IR handle 获取属性，保存 `vector<SpineMemref*>` 输入/输出列表；dispatch 不直接依赖 PIR Operation。SpineDefaultGraphExecutor 持有稳定的 memref 实例及 shape/字节 stride 元数据，并在建图时一次性建立各 item 的指针映射。整图输入输出仍要求完全连续。内部 memref 的最后 C 轴连续，W/H/D/B 可使用独立、正值、按元素对齐且覆盖内层物理跨度的字节 stride；redispatch 缓存实际布局，Run 从稳定描述符读取当前地址。单位维的 stride 归一化，空 tensor 不寻址；逻辑标量和缺省输入槽保持原样。OperatorItem 不绑定、重建地址列表或做 staging 复制，空间算子要求显式 channel-last 布局。

Default's FP32 single-output pointwise Conv1D/2D/3D can specialize to the
existing MMT4D operation with `mb=nb=kb=1` and `perm_inner=false`. The Default
consumer enables this choice explicitly; TileCompiler retains its registered
matrix blocks. Immutable group-one weights become module-init-owned
`[1,1,C,1,1]` storage. A native weighted channel reduction handles arbitrary
fixed positive C, then adds bias and clips. Its workspace contains a bounded
CN input tile and FP32 output tile per worker, borrowing shared storage when
it fits. Shape redispatch only changes spatial work and scratch scheduling;
FP16 and INT8 keep their existing accumulation contracts.

Default Mean/Max/Sum and Arg reductions use fixed semantic axes and actual
positive byte layouts. Contiguous affine [R,C] domains use existing NC/CN
kernels; other domains gather one complete reduction vector per worker into
external workspace. F16 Mean/Sum retain F32-or-wider accumulation and narrow
once. Generic `spe_reduce` is contiguous despite its stride-shaped signature.
Arg last ties use reverse gather and exact I64 index remapping; F16 uses the
existing scalar Arg tuple to preserve infinity/finite-extreme ties.
Known-rank dynamic extents recompute geometry on redispatch; scalar results
keep their logical rank. Native factories are declared in the existing
`impl/operator_dispatch.h`, without single-factory headers.

DynamicQuantizeLinear accepts F32/F16 input and I8/U8 payload output with F32 scale, and overrides the existing multi-output dispatch creator.
Worker summaries, both synchronization phases and encoding buffers are external;
no private tensor state or new barrier interface is introduced. DepthToSpace
is an explicit layout transform using byte copies and has no scratch. Rotary
reuses a private contrib row-range helper with selected kernels and external
scratch, so Run reads stable memrefs and one-worker prerun needs no Context.
No new operators are automatically added to the constant-preparation closure.

Default Softmax similarly assigns complete distributions from the flattened
outer/inner domain to workers and sizes CN column spans by its shared FP32
scratch contract. Calls retain the original physical byte pitches, including
worker boundaries inside one outer row; a planned private fallback covers
missing or undersized shared memory. NC keeps its existing row batching.

Attention 的 whole-operator adapter 通过相同稳定地址列表读取 `base`，并从已校验的 TensorSpec 建立实际内部字节 stride 快照；整图端口仍连续。Default 内嵌 metadata-only POD context，按 executor 的 arch/VLEN 选择稳定 kernel tuple，并通过 OperatorItem 的 memplan 借用每个 worker 的外部 workspace。Run 在栈上补入当前地址，优先使用足够容量的真实 TCM，否则使用外部 packed block；不分配内存或持有 tensor payload。公共 contrib wrapper 的单块 site 在 Prepare 时分配 metadata 与对齐的 worker scratch，容量增长采用事务式替换；公共入口与 runtime context ABI 不变。RotaryEmbedding 复用相同所有权规则，通过 geometry/容量规划多行 scratch。只序列化 head 和四个 scale 语义属性；`source_*` 与 `spine.*` 诊断字段不进入 contrib parser。

Gather has its own native item/dispatch. LayerNorm, RMS, SimplifiedLayerNorm,
SkipSimplifiedLayerNorm, InstanceNorm and GroupNorm share `spine_norm.cc` for
item creation and `spine_compute_norm_impl.cc` for one dispatch template.
Compile-time norm policies describe operand slots, geometry, auxiliary outputs
and adapters to the distinct public kernel entry points. Row staging, worker
partitioning, scratch planning and encoded INT8 DQ/normalization/Q are shared;
quantization orchestration does not belong in a floating normalization kernel.
Private typed kernel policies share row/statistics/affine mechanics while
preserving centered versus raw-moment variance, intermediate rounding and the
LayerNorm paired-row RVV path. RMS/Instance/Group expose only Y; optional statistics belong only to
the schemas that define them.
Default's checked layout type is private to `src/backend/default/tensor_layout.h`
and `spacemit::operator_impl`. BufferRecord owns one copy of its shape/stride
metadata, and stable memrefs borrow those arrays. LayerNorm validates gamma and
beta layouts as well as data/output layouts. Noncompact runtime affine values
are copied once per active worker into externally planned workspace, outside the
normalization row loop; compact and immutable affine payloads remain borrowed. LayerNorm uses
canonical PIR `axis` as the beginning of its complete normalized suffix, shared
with frontend fusion and TileCompiler. Import preserves input/output rank and
axis directly; no suffix Flatten/Reshape accommodation is needed. The schema
has one primary Y and seven normalized operand slots. Gamma and optional beta
match the complete logical suffix with optional leading singleton dimensions.
Dynamic inference preserves unresolved extents; dispatch validates concrete
geometry and computes C from the suffix product and rows from the prefix.
Non-last single-axis decompositions use explicit transpose/LN/inverse transpose.
The seven-slot QDQ form keeps FP32 affine and four immutable scalar encodings,
with external worker-private scratch for DQ, affine conversion and Q. The
public `LayernormQuantizeWorkspaceElements(C)` contract and quantized LayerNorm
kernel remain available to TileCompiler. Floating NC kernels need no scratch;
additive spatial Instance/Group entries reserve checked compact-channel statistics
through `SpatialNormWorkspaceElements(C)`. They consume independent positive X/Y
spatial/channel byte pitches and compact C/G affine. Default proves spatial-axis
coalescing separately for both operands and retains activation gather/scatter for
other ND pitches, still using compact affine. Complete N*G regions belong to one
worker each; no barrier or Run allocation is introduced.
Suffix execution passes real NC pitches and batches only runs with invariant
affine and legal dense ancillary output storage. Broadcast dependencies bound
affine reuse; runtime affine values are refreshed each Run. Skip's broadcast
residual input never becomes an assumed dense batch.
Kernel selection happens only at initialization; redispatch changes resolved
geometry/scheduling and scratch requirements. No affine/weight payload is
copied into the dispatch.

Gather keeps graph-owned constant INT32/INT64 indices and preserves the
importer's logical-scalar marker. It validates control bounds before worker
launch, then calls the scalar/RVV opaque 1/2/4/8-byte stripe kernel with element
strides. The scalar-index frontend canonicalization remains enabled; internal
Slice copying supports its eight-byte results. Default alone adds I64 Gather
data admission instead of widening the generic dtype set.
`Gelu` resolves to the existing unary consumer independently of source domain.
Default's capability, source validation and built-in lookup use the operation
type; FullOperator plugins still use their original exact domain-qualified keys
with precedence. Other operation-domain guards and other backends are unchanged.

输入/输出的数量和槽位在 item 创建时固定；算子契约在初始化/调度阶段校验，`Run` 不再重复检查数量或对固定槽位使用 `.at()`。可选输入分支与依赖本次调用的地址、重叠和 worker 检查仍按各算子的执行要求处理。

Default 单独启用 Stage2 的 ConvAddFusion，位置在 specialization、activation fusion 之后、init/forward 分离之前。融合产生 `pd_op.conv2d_im2col_mmt4d_with_binary`，复用 Conv MMT4D dispatch；14 槽中的 residual slot 9 为运行时输入，其余附加槽为不可变编码参数。Prepare DAG 从原始 SSA 参数重建为实数域，不能反推已经舍入的 HP 参数。原地写回必须通过 view/version 的完整生命周期证明，不能靠运行时复制 residual 到 output 来补救。支持范围和算术约定见 [Default inplace ConvAdd](tile_compiler/qdq_representation.md#default-inplace-convadd)。

`ComputeDispatch` 初始化时选择 kernel 并读取标量配置；专化算法的 mb/nb/kb、packing 和 epilogue 已由共享 PIR 属性确定。接口只保留 `WorkspaceBytes`、`ReDispatch` 和以下 const `Run`，没有 Prepare、preparation key、Bind 替换输入或私有 prepack buffer：

```cpp
void Run(const std::vector<SpineMemref *> & inputs,
         std::vector<SpineMemref *> & outputs,
         void * workspace,
         int64_t worker_id,
         int64_t worker_num,
         spert::Context * context) const;
```

Initializer context 和 Default persistent memory 统一持有常量 payload。`KernelDispatch` 填好常量 memref 的地址/shape/stride，建立 prerun 序列和内存计划，按依赖顺序实例化并执行；prerun 仅使用 scalar/RVV、单 worker、无 TCM，且只运行一次。运行时 item 借用其稳定输出地址，不复制常量快照。独立调用 OperatorItem 时，调用方必须保持外部 owner 和 memref 有效。常量内容、地址、dtype、shape 和 stride 都不可更新；常量及 prerun payload 保持连续；运行时 shape redispatch 不替换其存储。

`CompileProgram` finishes shared optimization and output materialization before
`TensorLayoutPlan::Analyze` runs once. The Default-local plan fixes storage
owners, exact/slice relationships, alias-only items and lifetime unions.
`ReCompile` calls InferShape, then resolves fixed dimension/prefix recipes into
byte pitches, offsets, spans and contiguous-run geometry. `KernelReDispatch`
allocates owner groups and updates existing dispatch schedules/workspace without
rediscovering aliases. Prerun payloads and kernel choices retain their lifecycle.

Only first/final-axis forward Split/Concat introduce new noncompact storage.
Normalize axes against the actual PIR rank. Split inherits source pitches and
adds a section offset. Concat places producer outputs into destination slices
before those producers execute; do not redirect already-populated buffers at the
Concat item. A single SSA descriptor serves every reader. Ordinary computation
writes its independently planned destination, which is compact unless constrained
by a Concat. No general compaction adapter or padding policy is required.

Admission is per operation: conflicting/repeated destinations, immutable or
external input relocation, independent caller outputs, unrepresentable views,
and overlapping live versions preserve the original copy path. Existing complete
Split partitions can be rejoined. Dynamic -1 placeholders do not prove shape
identity; physical-view proofs must follow operation semantics or known concrete
geometry. Recheck an earlier batch-view placement if its owner later acquires
channel pitches. Reshape views preserve physical chunks and final-axis contiguity;
in-place ConvAdd requires the residual's exact mapping and protects overlapping
old-version readers and graph outputs. Explicit Copy is a materialization boundary.

Owner lifetimes cover the earliest producer through the final reader of any
member. Allocation keeps the existing aligned 8 MiB arenas and oversized blocks;
members may have unequal logical sizes and nonzero offsets. Validate member span
containment after shape inference. Bind internal bases once per allocation;
Predict validates compact caller roots and updates only their precomputed dependent
views. Validate both external input and output ranges against cached runtime
and prerun block capacities before publishing their bases; retained arena tails
remain executor-owned after a smaller replan. Do not rebuild TensorLayouts or
walk all internal descriptors in Predict.

Keep one OperatorItem per PIR operation for inspection. Alias-only items need no
ComputeDispatch and are omitted from the execution list. The executor marks
managed dispatch bindings validated only after proving all input/output regions;
independent dispatch users keep their existing conservative overlap checks.
Disjoint channel slices may have overlapping enclosing spans, so address-span
checks alone cannot replace the compiled region proof. Every selected kernel must
support natural element alignment and independent pitches and must leave sibling
channels, tail lanes and pitch holes untouched. Add storage-plan tests in
`test/backend/default/runtime/default_tensor_layout_test.cc`; operator tests remain focused
on numerical semantics. The single framework source shares compact-versus-pitched
dispatch references and sentinel storage checks instead of duplicating numerical
operator reference implementations. Public SpineMemref and shared frontend/TileCompiler
contracts are unchanged.

Runtime `pd_op.matmul_mmt4d` has a separate `spine_compute_matmul_mmt4d.cc`
dispatch and retains the semantic nine operand slots. Both matrix payloads are
forward values; only immutable scalar encodings may be retained as members.
Kernel initialization chooses MMT4D and packing artifacts; redispatch updates
broadcast geometry, independent operand/output byte pitches, scheduling and
external workspace. Runtime batch offsets and transposed matrix packing use
those actual layouts; immutable prepared RHS remains compact. A pack that cannot
express a physical discontinuity stages only its bounded M tile, not the whole
value. Output tiles stop at physical row/batch boundaries.
Full padding rows and padded-K integer row/column corrections belong to the
per-worker workspace. There is no Prepare, owned prepack buffer or first-input
cache. Default's scoped QDQ accepts F32 real-domain fixed per-tensor signed
INT8 encodings; the shared unscoped binder and TileCompiler retain their
constant-weight/floating runtime contracts.

Default pointwise QDQ separates IR encoding slots, execution-consumer capability
and native-kernel encoding limits. `SupportsDefaultPointwiseQdq` accepts all
registered unary/binary semantics; `SupportsTileCompilerPointwiseQdq` retains
TileCompiler's own implemented lowering set. Both use immutable per-tensor F32
scale/I8 zero-point operands and F32 real-domain boundaries. Floating pointwise
ops retain their actual operands (including optional Clip bounds or existing
null tails); only `precision=int8` normalizes to five unary/eight binary slots.
Pow uses a Tensor RHS and broadcast inference. The legacy scalar-to-tensor Pow
rewrite accepts only floating, unencoded operations and preserves an existing
SSA RHS rather than replacing it with a default exponent.

| Consumer | Unary QDQ fusion | Binary QDQ fusion |
| --- | --- | --- |
| Default | Relu, LeakyRelu, HardSigmoid, HardSwish, Sigmoid, Swish, Gelu, Elu, Celu, Selu, Clip, Sqrt, RSqrt, Abs, Neg, Log, Erf, Reciprocal, Softplus, Softsign, Sin, Cos, Tan, Sinh, Cosh, Tanh, Floor, Ceil | Add, Sub, Mul, Div, Pow, PRelu |
| TileCompiler | Clip, Swish, HardSwish, Gelu | Add, Mul |

Default's INT8 dispatch selects an existing native quantized function only when
its encoding limits hold. Otherwise it selects the existing F32 and DQ/Q 2D
functions once, then executes bounded DQ -> F32 operation -> Q tiles. This also
handles legal encoding ratios outside a native fixed-point kernel's range.
Unary needs two aligned F32 buffers; binary needs three. Tile capacity derives
from configured worker-local TCM and current worker element count. Missing or
too-small TCM uses an externally planned private workspace; without configured
TCM each buffer is one memory-alignment unit. No full-tensor floating temporary,
allocation, binding or barrier is introduced in Run. ReDispatch updates only
shape, broadcast strides, worker partition and scratch sizing; constants and
function pointers remain immutable. Binary compact rectangles preserve left
and right scalar/broadcast roles and operand order. Ordinary output-alias
restrictions still apply. Prerun uses only its scalar/RVV architecture.

Binary scheduling coalesces adjacent compact/broadcast dimensions only when
both operands and the output preserve their address mapping across the boundary. Equal-shape
compact operands and true global scalars therefore use long flat spans;
row-only/channel-only broadcasts keep their necessary boundaries. Floating
and quantized binary share this analysis and preserve operand order, while
the FP32 QDQ bridge additionally bounds each rectangle by its scratch
capacity. Compact Unary and per-tensor Q/DQ retain flat worker spans. For
pitched storage, PhysicalRowSchedule caches the largest shared contiguous suffix,
independent row pitches and row-run limits, preserving kernel column widths and
native INT8 width-dependent selection. Full rows form rectangles; worker boundary
fragments, outer gaps and per-axis encoding changes stop each rectangle. A
singleton C axis may still have padded W rows. Unary's FP32 bridge gathers/scatters
through its existing DQ/Q calls and keeps the FP32 operation flat. Requantize uses
bounded byte gather/conversion/scatter when several pitched rows fit the existing
TCM/workspace budget, always invoking its original conversion with rows=1.
Single rows and rows wider than capacity retain direct calls. This preserves
legacy RVV rounding without selecting its four-row FP16 mode. This supports only
contiguous final C with positive nonoverlapping outer pitches, not arbitrary
inner element strides or externally pitched graph ports.

`source_name`, `source_domain` and `source_opset` are provenance, not arithmetic
attributes; unknown semantic attributes still prevent fusion. Celu/Selu
parameters and constant Clip bounds are retained; Softplus accepts only the
implemented default beta/threshold. Observed/shared floating DQ values remain
live for their other consumers. Schema expansion does not widen TileCompiler's
fusion or concat-producer retarget set. Signed RVV Sigmoid retains the explicit
F32 DQ/Sigmoid/Q code boundaries through its corrected reduction/refinement;
a one-code local tolerance alone is insufficient for repeated SE gates.

权重打包、对齐 pad、column correction、scale 转换和 HP bias 转换均为显式 PIR prerun op。语义前端保留浮点 Conv bias 的声明类型，由共享 Stage2 专化中的 `CastBiasToF32` 生成所需转换；常量 DQ/Cast 闭包在 prerun 执行，运行时 bias 转换留在 forward。普通 epilogue 消费 FP32 bias，HP epilogue 消费显式转换后的 FP16 bias。共享 Stage2 在选择 kernel 分块之前应用 `disable_float16_epilogue` 和量化安全证明，检查逐通道 scale 及折叠 bias 的 FP16 可表示性；不允许 runtime dispatch 自行更换 epilogue ABI。

迁移 `src/backend/default_legacy/impl` 时保留旧实现，在新接口适配其调度策略，包括线程划分、分块、TCM 容量/对齐/拷贝/复用和 DDR 回退。临时 activation packing、group tail 和 TCM staging 使用外部 workspace，不在 dispatch 保存 tensor payload。复制使用 `spe_memcpy`，填充使用 `spe_fill_n`。各 worker 直接使用 item 自己的输入/输出 vector；const Run 只读这些列表和 memref 描述符，不修改共享调度或常量状态。

Dense 的 tile 搜索与最终执行使用同一布局策略，默认共用 `PlaceDenseStorage`；DirectConv 可提供显式 placement 回调来处理已证明安全的共享尾读。两者都使用真实、对齐后的 A/B/epilogue 字节数判断驻留。`MakeDenseSchedule` 接收按候选 M/N tile 计算 metadata 大小的回调；常量 MatMul/Conv 返回每组实际大小，双变量 MatMul 按 padded M/N 计算运行时参数及量化行列修正。选定 tile 后直接生成最终 TCM 布局和外部 workspace，不能再用另一份 metadata 估算覆盖预算。候选枚举和工作量平衡规则保持不变；合法的 DDR 候选仍参与搜索。默认 primitive 管理架构保留量及 B、A、metadata 的放置优先级；DirectConv 回调保留相同预算约束，并显式区分写入区域和只读尾区。DirectConv 的完整可读范围和 expanded Conv 的完整输出行都必须计入候选资源需求。

`AlgorithmEpilogue` 初始化时根据固定输入槽位和 epilogue flags 建立 staging 字段描述，大小计算、group 拷贝和 kernel 参数绑定共用字段偏移。普通浮点仅保留实际 bias；普通 bias/scale 使用 FP32，HP bias 与 HP scale 分别按各自 flags 使用 FP16，column sum 保持 INT32。缺失或未使用字段不占 staging 空间，其 ABI 指针和 stride 为零；零 metadata 不做拷贝或地址运算。保留字段按 NB 补齐并初始化尾部，各输入保留自己的 logical/padded group stride。动态 bias 每次从当前输入读取，常量 payload 的所有权和 prerun 生命周期不变。双变量 MatMul 的浮点路径同样只为实际 bias 分配 metadata，INT8 仍保留完整的 padded 行列修正。

`ComputeDispatch` 基类和所有 `Create*Dispatch` 工厂声明统一放在
`src/backend/default/impl/operator_dispatch.h`；新增工厂在该头文件中声明，
具体实现留在对应的 `impl/*.cc`，不另建仅含声明的算子头文件。

Unary/Binary 通过 `CreateUnaryDispatch` / `CreateBinaryDispatch` 等工厂创建 `ComputeDispatch`。`test/backend/default/operator/` 统一构造 ONNX 语义的 SpineGraph，经 Executor Compile/Predict 验证输出正确性；类型覆盖纳入同一组参数化 input/output dtype 用例，不直接调用 dispatch 或检查其 workspace 等实现细节。Binary 浮点/INT32 与 INT8 dispatch 保持一致的构造、workspace、ReDispatch、Run 和调度代码布局。Unary/Binary、Cast、Q/DQ/Requantize 统一使用 `spine_kernel_ext` 的 2D kernel，构造时按真实 artifact 固定 scalar/RVV 函数。ReDispatch 只校验固定的 op/dtype/arch/编码并更新广播 stride 和线程划分。Binary 用行列 extent 表达广播，仅在两输入及输出的地址映射均合法时合并连续行组成矩形，跨 worker 的部分行独立处理；不再选择 vv/vs 函数或逐元素模拟左侧标量 PRelu。标量左侧的 Sub/Div/PRelu 保持原操作数顺序。Unary/Binary 浮点和 INT8 候选仍分文件；专化 dense dispatch 按 PIR 算法合同消费外部 payload，共享几何、epilogue 和调度 helper，不重建私有准备协议。

定向验证覆盖两种 IR adapter、当前地址绑定、动态 shape A→B→A、外部常量生命周期、prerun 只执行一次、依赖同步以及 TCM/DDR 边界。测试不能通过在 dispatch 后修改常量来假设存在隐式快照。新增支持同时更新 [Default 支持表](supported_operators.md#default-迁移范围)。host 测试通过不代表 K1/K3 硬件或性能已验证。

异常统一使用 `core/spine_exception.h`，由 `utils/utils.h` 引入。一般运行失败使用 `SPINE_THROW_EX` / `SPINE_EXPECT`，非致命提示使用 `SPINE_WARN_EX`；需要保留异常类别时使用 `SPINE_THROW_INVALID_ARGUMENT`、`SPINE_THROW_OVERFLOW`、`SPINE_THROW_LOGIC_ERROR`，它们通过 `SPINE_THROW_TYPED` 统一格式化。参数校验与大小溢出必须保留对应类型，避免破坏 support probe 的异常筛选。动态内容用格式化参数传入，不把节点名或错误内容当作 format string；不要为了迁移宏将执行失败降级为 warning。


计算对象统一命名为 `Spine...Dispatch`；非量化 Binary 的 FP32/FP16/INT32 使用同一 `SpineBinaryDispatch`，量化实例用 `...Int8Dispatch`。`std::string_view Name()` 只返回小写下划线名称，例如 `unary`、`unary_int8`、`binary`、`binary_int8`、`conv_nd_mmt4d`、`conv_nd_mmt4d_int8`、`conv2d_direct`、`conv2d_direct_int8`、`conv1d_direct_int8`、`quantize`、`dequantize`。这些名称标识实现路线，不能替换 OperatorItem 的源节点名称。


View 使用 `pd_op.reshape/flatten/squeeze/unsqueeze/assign` 的真实 schema：Flatten 为 `start_axis/stop_axis` 闭区间，Squeeze/Unsqueeze 为 `axis`。ONNX Flatten 的两段乘积及 `axes` 属性转换只在 importer 完成。不可变整数 shape/axis 可缓存为调度元数据，dispatch 不拥有输入 tensor payload；常量 view 由共享 prerun 管理。Identity 对应 `pd_op.assign`，不注册伪 `pd_op.identity`。

Split、Concat、Slice 各自使用独立 Item 与 Dispatch 文件；未通过布局计划零拷贝准入的 Split/Concat 与 Slice 复用 scalar/RVV `spe_memcpy2d`，覆盖同类型 1/2/4 字节元素并保持位模式。Split 使用多输出接口；Split/Concat 按逻辑元素分配 worker 的复制区间，再合并完整行，axis=0 的连续大块也能分给多个 worker。Slice 合并连续尾部维度，外层按坐标寻址；连续矩形使用 2D copy，内层非连续或倒序切片退化为元素行。kernel 在构造时固定，ReDispatch 只更新几何与调度，Run 不重建地址列表或校验固定 arity。参数和形状规范见 [共享前端约定](tile_compiler/frontend_canonicalization.md#split-and-slice-parameters)。常量 Concat 使用已有 prerun；Split/Slice 不额外引入常量提升规则。测试共用字节宽度类型矩阵，独立坐标参考逐字节比较，并由 Executor 验证外部输出边界。

Cast 构造时根据真实 artifact 选择 kernel；redispatch 不选 kernel，转换矩阵见支持表。Quantize/Dequantize/Requantize 的 Item 入口集中在 `spine_quantize_linear.cc`，factory 与 compute dispatch 保持独立。Q/DQ 共用编码 helper，不拥有 scale/zero-point 缓冲；逐通道编码按相同参数的连续区段调用 2D kernel。FP16 Quantize 直接读半精度输入，不分配 FP32/INT16 中间 tensor；DQ 使用 FP32 scale/math，输出 FP16 时只在最终存储窄化。Celu FP32/FP16 与 UINT8→FP16 DQ 使用扩展 scalar 实例。

Native Conv scheduling keeps ordinary MMT4D, expanded MMT4D and constant MatMul
in independent dispatch implementations. In ordinary Conv, select outloop
im2col when N partitions reuse A; all workers must reach its producer/consumer
barrier, including workers without a GEMM tile. An inloop plan uses MN and
private tile storage. Expanded Conv uses fused packing and complete-row MN;
score M in pixels, including the actual epilogue reservation, before rounding
the chosen tile to rows. Recheck A/TCM capacity after row rounding, since even
one output row may exceed TCM. Complete MB calls read the external C4 input
directly only when W pitch equals logical C bytes and the full access window
stays within one image. Other pitches and partial MB calls use initialized
bounded window staging.
IME1 INT8 k3s2 and IME2 FP16 k3s1/k3s2 Direct2D admit logical row pitches with
`max(4096, (physical_MC-logical_MC)*KC*MB*KB*element_bytes)` terminal read space.
Only unstored M lanes consume the extra reads. A may precede B in TCM and borrow
its read-only bytes, but packing/copying must keep all write regions disjoint;
DDR fallback still allocates the full independent guard. A placement callback
is shared by tile scoring and execution, preserving the default B-first policy
for other dense callers. Evaluate A and B residency independently and count an
overlapping read extent only once. B spilling permits A-only placement and MN
order without additional B copies.
Only compact-row Direct NM plans may cache A when both tile loops repeat and
`n_threads==1`. Physical-row plans retain their original packing behavior,
avoiding new DDR copies of the complete unused tail panels in every row.
The existing 4 MiB per-worker limit bounds invocation workspace. Cache only the
actual tile's initialized payload, excluding read guards; replaying a guard
could overwrite B. Rebuild slots on each frame/batch/group's first N pass.
M-partitioned output sections may have overlapping input halos; N-partitioned
workers must not duplicate the complete same section in private caches.
Rank-two im2col selects registered extension fixed-geometry kernels or the
common fallback once during initialization. Both compact and pitched inputs
use actual element strides. Decompose each per-image linear output range into
head partial/full-width middle/tail partial rectangles, keeping destination
rows in `[KH,KW,Cg]` order. Empty input retains pad-only filling; rank-one/three
and outloop synchronization are unchanged.
Do not introduce a private constant cache while changing these schedules.
Rank-one Direct uses width tiling with six-dimensional prepared weights;
reusing a 2D kernel at KH=1 does not change the PIR activation rank.

### Dimension-specific Resize

ONNX Resize is imported as `pd_op.resize1d`, `pd_op.resize2d` or
`pd_op.resize3d` according to tensor rank, with channel-last geometry. Default
uses `spine_resizend.cc` and a shared rank-parameterized compute dispatch;
TileCompiler registers and lowers only `resize2d`. Keep the original 2D kernel
ABI when extending dimensions. [Supported geometry and kernel contract](okf-helper/references/resize.md).
For equal integer nearest/asymmetric/floor upsampling, Default groups complete
source-pixel fanout rectangles, copies each rectangle once into worker TCM and
consumes it one source row at a time through the existing NB32 kernels, finishing
each row's channel slices before advancing. Redispatch subdivides width or
channels to fit TCM and fill workers; absent or insufficient TCM reads the same
rectangle directly from its original pitched storage. Copy pitches count bytes,
Resize pitches count elements, and cropped views keep their global origins.
Other modes retain generic
scheduling, independent input/output pitches and the existing numerical rules.

### Default contrib whole-operator consumers

`spine_yolo_decode.cc` demonstrates adapting an existing fused `pd_op` through
an ordinary OperatorItem and a dedicated ComputeDispatch. Metadata-only contrib
Prepare initializes a site at redispatch; Forward receives borrowed live bases
through actual internal shape/byte-stride stack descriptors and the actual Spert worker context. This
is distinct from tensor preparation: weights/constants remain executor-owned,
and the dispatch adds no prepared payload, outer work partition or workspace.
The existing FP32/FP16 six-input contract and byte strides are documented in
[the operator-call contract](tile_compiler/operator_call.md#default-execution-adapter).

For single-axis Permute, prove any collapsed `[batch, M, N]` input and
`[batch, N, M]` output mappings during redispatch before using native matrix
kernels. Keep separate input/output batch and row byte pitches, including
destination slices assigned by Concat. Compactness alone is too restrictive;
unrepresentable physical chunks retain the coordinate fallback. Tests must
cover independent batch gaps and partial matrix tiles so native calls cannot
overwrite adjacent slices or padding.

Copy-mode Concat caches each destination section layout and reuses the same
physical rectangle schedule as Unary/QDQ. Each memcpy2d call has independently
validated source/destination pitches and cannot cross an outer pitch gap. Run
performs no metadata allocation. Requantize byte scratch is bounded by the same
worker-local TCM/workspace policy as FP32 bridges; redispatch updates its size
before OperatorItem allocates workspace, including dynamic shape changes.


Default quantized Mean/Sum reuse the reduction geometry with five encoding
slots and complete centered integer accumulation before final conversion. Max
uses a single I8 code input; its DQ transport and any output requantize remain
separate. No initializer is reread by shape redispatch. LogSoftmax shares the
Softmax execution schedule and selects existing extension NC/CN kernels once;
legacy ONNX suffix flattening is explicit in imported attributes and uses
external staging only when the physical suffix is noncontiguous.
