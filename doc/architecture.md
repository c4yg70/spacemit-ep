# SpacemiT-EP 架构设计文档

## 概述

SpacemiT-EP 作为 ONNX Runtime 的 Execution Provider，负责将 ONNX 模型中支持的算子子图卸载到 SpacemiT RISC-V 芯片上执行。整个系统遵循 ORT EP 标准接口，实现了从图分区、图优化、编译到推理执行的完整流程。

## 整体架构

引擎的命名空间按模块划分，跨模块类型与前置声明使用其定义所在的命名空间：

| 目录 | 命名空间 | 主要类型 |
|------|----------|----------|
| `src/framework/` | `spacemit::framework` | `SpineGraph`、`SpineNode`、`SpineTensor`、`SpineGraphExecutor`、图边界描述符、运行配置、插件 registry / loader |
| `src/optimizer/` | `spacemit::optimizer` | `SpineGraphTransformer` |
| `src/backend/default_legacy/` | `spacemit::operators` | `SpineDefaultLegacyGraphExecutor`、`SpineOperator`、`SpineComputeDispatch`、`SpineComputeContext` 及 packed tensor |
| `src/backend/default/` | `spacemit::operator_impl` | `SpineDefaultGraphExecutor`、IR 无关的 OperatorItem、PIR init/forward 与内存计划 |
| `src/backend/` | `spacemit::backend` | 后端选择、轻量 capability、执行器工厂与各后端实现目录 |
| `src/llm/` | `spacemit::llm` | LLM 参数解析、推理引擎与 vision 会话 |
| `src/core/spine_memory_planner.*` | `spacemit::storage` | 缓冲区生命周期与内存复用求解器 |

`operator` 是 C++ 关键字，因此算子命名空间使用复数 `operators`。公共 SDK 的
`spacemit::core` / `spacemit::plugin` 以及 ORT 适配层的原生 API 使用方式保持不变。
图、执行器基类与内部插件 registry / loader 集中在 `src/framework/`，共同构建为 `spine_framework`。
内部调用方使用 `framework/...` 头文件和 `spacemit::framework` 类型；不保留旧目录或命名空间别名。
公开插件类、C 入口与 ABI version 2 保持不变，仅将注册器的内部友元指向 framework registry。

```mermaid
flowchart TD
    A[Provider option: fixed implementation] --> B[ORT GetCapability]
    B --> C[ORT fused graph]
    C --> D[OrtGraphImporter: complete SpineGraph]
    D --> E[Factory CheckAndLegalizeGraph: dispatch to selected backend]
    E --> F[CreateSpineGraphExecutor]
    F --> G[DefaultLegacy: SpineOperator and native dispatch]
    F --> V[Default: PIR and OperatorItem]
    F --> T[TileCompiler: PIR and generated module]
    F --> M[MLIR: lowering and generated module]
```

Each EP instance selects exactly one branch with the provider-only option
`SPACEMIT_EP_IMPL_BACKEND` (`default`, `default_legacy`, `tile_compiler`, `mlir`).
`default` selects the PIR implementation in `src/backend/default/`;
`default_legacy` selects the original `src/backend/default_legacy/` implementation.
ORT partitioning uses the backend-independent union whitelist in `SpineOpManager`.
After ORT graph import, `DoCompile` calls the executor factory's
`CheckAndLegalizeGraph(kind, graph)` before creating any executor. The factory
also owns `SpineImplBackendKind`, backend names, option parsing and build
availability in `spine_executor_factory.h` / `.cc`. It dispatches graph
legalization and validation to each backend's capability implementation;
backend-specific rules stay in that backend's directory. An unsupported node fails compilation with its
backend, node name and operator type; it is not silently excluded or reassigned.
There is no backend partition or synthetic region after SpineGraph import.
TileCompiler's graph entry point materializes immutable shape/axis attributes before checking nodes;
the source graph fingerprint is computed before these derived attributes.
The shared `spine_graph_validation.h` helpers provide node diagnostics and layout
metadata adaptation without selecting backends or owning their acceptance rules.
Backend predicates check converted channel-last nodes directly; their metadata
adapter handles source-layout spatial nodes by domain/explicit layout, never
by dimension-size guesses, without mutating source tensors or initializer relationships.
Multiple ORT fused graphs use the same implementation. Failure is reported by
that implementation without routing to another SpacemiT backend. ORT's own
CPU fallback policy remains independent. See [configuration](configuration_reference.md).


---

## EP 入口

**核心类**: `SpacemitEp`
**源文件**: `src/frontend/onnxruntime/spacemit_ep.h` / `.cc` and `src/frontend/onnxruntime/spacemit_ep_lib_entry.cc`

`src/CMakeLists.txt` 无条件定义 `onnxruntime_ep_spacemit` 共享库 target。ORT 接入代码及配套头文件集中在 `src/frontend/onnxruntime/`；
该目录的 `spine_frontend_onnxruntime` 静态 target 只包含图导入器。
公共 capability 与 op manager 位于 `src/frontend/`，由 `spine_frontend` 静态 target 编译，
EP、插件桥接和测试共享它。图分区代码属于
`src/framework/` 的 `spine_framework` target，不重复编译到 EP 或 framework 测试中。

通过公开 `OrtEp` / `OrtEpFactory` C vtable 接入 ORT 1.31.1。`RegisterExecutionProviderLibrary` 加载工厂，`AppendExecutionProvider_V2` 将设备加入会话；不依赖 ORT 私有 `IExecutionProvider`。`src/frontend/onnxruntime/OrtGraphImporter` 通过公开图 API 直接构造 `SpineGraph`，供 capability、分区、优化和执行器使用。实现以下关键接口：

| 接口 | 说明 |
|------|------|
| `GetCapability()` | 调用 `GraphPartitioning()` 确定 EP 支持的节点分组 |
| `GetPreferredDataLayout` | 返回 `NHWC`，通知 ORT 进行布局转换 |
| `Compile()` | 对每个 fused subgraph：构建完整 SpineGraph → 工厂创建指定后端的执行器 → 返回 OrtNodeComputeInfo |
| `OnRunStart()` / `OnRunEnd()` | Profiling 计时与线程入口处理 |

### EP lifecycle

The EP owns one `OrtExecutorPool` per fused node and independent executor
replicas. Each executor owns its graph and prepared buffers. SpineGraph owns
initializer payloads through `shared_ptr<const TensorProto>`; graph copies share
those immutable payloads without a separate storage object. Numeric typed
initializers are normalized to raw bytes once when added to the graph; already-raw
payloads are reused. Overridable initializers retain input/default semantics and
are never treated as immutable constants.

```mermaid
sequenceDiagram
    participant ORT
    participant EP as SpacemitEp
    participant GE as Selected concrete executor
    ORT->>EP: Compile(fused graph)
    EP->>GE: Create(graph, typed options)
    ORT->>EP: Compute
    EP->>EP: Acquire executor slot
    EP->>GE: BindInputs
    EP->>GE: Compile (first compile or supported shape update)
    GE-->>EP: Concrete output metadata
    EP->>ORT: Allocate outputs
    EP->>GE: BindOutputs
    EP->>GE: Predict (launch and wait)
    EP->>EP: Release slot, including failure paths
```

Source graphs, mutable runtime state and generated modules are not shared
between execution replicas. Each owned graph retains the shared source payloads
for the lifetime of borrowed constant views. `GetCapability` consults only the shared
union whitelist and never constructs an executor, starts a stream or triggers JIT.
Backend exclusions are enforced on the complete imported graph during `Compile`.

---

## 图分区

**源文件**: `src/framework/spine_graph_partitioning.h` / `.cc`

图分区模块接收 `IsNodeSupported` 回调函数，遍历导入后的 `SpineGraph`，将 EP 能支持的节点分组为连续子图。frontend 返回的临时节点映射把 Spine 节点索引转回本次回调的 `OrtNode*`，供 `EpGraphSupportInfo_AddNodesToFuse` 报告分组；ORT 句柄不进入图层，也不跨回调保存。

节点是否支持由 `SpineOpManager` 判断，它维护了一个以算子类型（OpType）为 key 的注册表，每个算子关联一个 `SpineNodeCapability` 实例来做更精细的验证。

---

## 算子管理

**核心类**: `SpineOpManager`
**源文件**: `src/frontend/spacemit_op_manager.h` / `.cc`

它和 `spacemit_node_capability.{h,cc}` 共同组成公共前端能力层，输入为 `SpineNode` / `SpineGraph`，
维护各后端支持能力的并集白名单，不感知所选 backend；保留 ONNX 算子和扩展 domain 的公共支持性规则，不接收 ORT 图句柄。后端特有的 dtype、shape 与属性限制在 `DoCompile` 导入整图后检查，失败直接报错。插件 API 和 legacy bridge 使用 `spacemit::plugin`；内部 registry 和 loader 使用
`spacemit::framework`。桥接层通过显式限定名使用 framework 与后端类型。

### 注册表机制

`ops_map_` 存储所有支持的算子，每个算子注册为 `<OpType, SpineNodeCapability>` 对：

```cpp
ops_map_.emplace("Conv",
    std::unique_ptr<SpineNodeCapability>(new SpineConvNodeCapability(float_dtype)));
```

### 能力判断继承层次

```
SpineNodeCapability（基类，纯虚）
├── SpineNodeDefaultCapability    — 通用算子（仅检查 dtype）
├── SpineConvNodeCapability       — 卷积（检查 kernel/spatial 维度等）
├── SpineGemmNodeCapability       — GEMM/MatMul（矩阵维度验证）
├── SpinePoolNodeCapability       — 池化（kernel/stride 验证）
├── SpineReduceNodeCapability     — 归约（axes 验证）
├── SpineResizeNodeCapability     — Resize（模式/尺度验证）
├── SpineTensorNodeCapability     — 张量操作（形状验证）
└── SpineSoftmaxNodeCapability    — Softmax（axis 验证）
```

### 算子过滤

支持两种禁用机制（通过 Provider Options 配置）：

- `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER`: 按算子类型（OpType）禁用，分号分隔
- `SPACEMIT_EP_DISABLE_OP_NAME_FILTER`: 按节点名称（node.name）禁用，分号分隔

---

## 图表示

**核心类**: `SpineGraph` / `SpineNode` / `SpineTensor`
**源文件**: `src/framework/spine_graph.h` / `spine_tensor_info.h`

| 类 | 职责 |
|---|------|
| `SpineGraph` | 子图容器，管理节点和张量的拓扑关系，持有可由图副本共享的 initializer 数据 |
| `SpineNode` | 算子节点，包含 OpType、属性、输入输出引用 |
| `SpineTensor` | 张量，维护 shape/type/format、producer/consumer 关系、动态形状标记 |

### Framework import boundary

`src/frontend/onnxruntime/` is a separate `spine_frontend_onnxruntime` target.
It depends on the public ORT SDK and `spine_framework`; `src/framework/` contains no
ORT graph handles or framework accessors. `GetCapability` and `Compile` import
their own graph because ORT may transform and fuse nodes between callbacks.
There is no intermediate description or internal viewer graph.

The importer owns copied ONNX types, attributes and initializer payloads. It
preserves empty optional ports, source schema versions, model IR/opset metadata,
scalar rank, unknown rank, symbolic dimensions and zero dimensions. Adjacency
comes from native tensor producer/consumer edges. Unsupported non-tensor values
and attribute kinds exclude their nodes from capability; decoding errors fail
the import without publishing a partial graph.

Graphs with implicit capture inputs stay on ORT as a whole: SpineGraph does not
yet represent control-flow capture edges, and partitioning an incomplete
dependency graph could introduce cycles. Anonymous nodes receive index-based
internal names so existing decomposition passes can generate distinct tensors.

Initializer membership distinguishes immutable constants from overridable input
defaults. Only immutable constants may be folded. Graph clones and extracted
regions share immutable payloads; each executor's graph retains them while any
backend view borrows their bytes. Graph initializer entries expose logical
metadata and raw bytes directly, without an additional weight copy. Ordinary
sessions keep `drop_constant_initializers=false`; overridable inputs can use
caller buffers or the graph-owned default. EPC compile-only uses the same
graph-owned initializers.

Runtime input/output order is copied from the fused node's public port API before
graph rewrites. It is independent of optimizer topology and initializer order.
The graph fingerprint and original activation-quantization fact are also captured
before rewrites. The public custom-plugin `SpinePluginGraphViewer` ABI remains,
but its internal pointer references this same `SpineGraph`.

---

## 图优化

**核心类**: `SpineGraphTransformer`
**源文件**: `src/optimizer/spine_graph_transformer.h` / `.cc`

Default 使用共享 PIR 前端；完整的 legacy Transformer 仅在 DefaultLegacy 中运行，其 `Apply()` 包含 13 个优化 Pass，按固定顺序依次执行：

| 序号 | Pass | 功能 |
|------|------|------|
| 1 | DecomposeDynamicQuantizeMatMul | 拆解 DynamicQuantizeMatMul 为 DequantizeLinear + MatMul |
| 2 | MatMulIntegerFusion | 融合 MatMulInteger → Cast → Mul 模式链 |
| 3 | CSELeaglization | 公共子表达式消除 |
| 4 | SwishFusion | 融合 Sigmoid+Mul 为 Swish |
| 5 | ActivationFusion | 融合 Conv/Gemm 后的 Relu/Clip |
| 6 | SimplifyPool | 池化简化（预留） |
| 7 | TransposeOptimization | 消除互逆 Transpose 对 |
| 8 | TransposeConvExpand | Transpose+Conv 融合展开 |
| 9 | ConvBinaryFusion | 1×1 Conv+Add 融合（非 A100） |
| 10 | DynamicQuantizationLeaglization | 自动插入动态量化节点对 |
| 11 | QLinearLeaglization | 量化类型规范化 |
| 12 | CastMovement | Cast 节点位置优化 |
| 13 | TransposeMatMulOptimization | Transpose 吸收入 MatMul transB 属性 |

详细说明请参考 [图优化 Pass 文档](graph_optimization_passes.md)。

---

## Graph executors

`framework::SpineGraphExecutor` (`src/framework/spine_graph_executor.*`) is a small
abstract lifecycle and boundary owner. It owns the complete SpineGraph,
ordered I/O, stable `SpineGraphTensor` descriptors
and common allocator/hardware/thread/profile options. It does not own operator
lists, a shared shape cache, execution plans, packing, IR, JIT or backend
callbacks. `Compile()` and `Predict()` are the only backend lifecycle virtuals.

`BindInputs` and `BindOutputs` copy metadata and addresses, not payloads.
`SetOrderedInputs` binds graph-owned initializer defaults once and builds a
per-executor runtime input list containing original port indices and stable
boundary-tensor pointers. Immutable initializers and unused ports are excluded.
The ORT callback, input binding, shape signature and backend runtime-input scans
iterate this list without reclassifying constants. Reordering boundary inputs
rebuilds the list. Overridable initializers remain runtime inputs: a caller buffer
overrides the default, while an absent input restores the graph-owned default.
Compact byte strides are required. Absent optional inputs differ from empty
tensors, and scalars keep rank zero at this boundary. DefaultLegacy alone adapts a
scalar to its existing `{1}` plus scalar flag. Output shape is published before
caller allocation. Exported views, constants and duplicate values are
materialized when caller-owned destinations cannot alias their backing storage.
A failed compilation never publishes ready state; teardown retains ownership
of any partially created resources.

| Concrete executor | Implementation ownership |
| --- | --- |
| `operators::SpineDefaultLegacyGraphExecutor` | Full legacy Transformer, SpineOperator/post-op order, device dispatch initialization, packed tensor/dominator state, interval or sequential memory plan and worker barriers |
| `operator_impl::SpineDefaultGraphExecutor` | Whole-graph PIR frontend, specialization, init/forward items, scalar/RVV prerun once, persistent/runtime memory and stable per-item memrefs |
| `backend::SpineTileCompilerGraphExecutor` | PIR frontend/lowering, session, JIT toolchain/artifact, per-instance runtime callbacks and synchronous forward |
| `backend::SpineMlirGraphExecutor` | Independent pure shape inference/attribute helpers, MLIR builder/lowerings, constant binding, JIT module and runtime resources |

DefaultLegacy includes direct runtime shape/axis parameter values in its shape cache
without hashing activation payloads; static metadata changes are rejected.
It preserves supported dynamic recompilation. Default updates existing
item geometry without repeating immutable prerun. TileCompiler compiles its
first concrete shape and rejects changes after dispatch. MLIR rebuilds its
module when its supported concrete signature changes. Address-only changes do
not trigger kernel selection or JIT. Backend-specific options live beside each
implementation; the common options contain no compiler or legacy policies.

Legacy tensor storage and memory exploration live in `src/backend/default_legacy/spine_tensor.*`
and `spine_memory_utils.*`. Only DefaultLegacy and its plugin adapters use
`OnnxTensorData`, packed layouts, `SpineComputeContext` and the node-index to
operator map. The semantic SpineGraph has no runtime operator pointer, backend
marker or synthetic graph handle. Its constant-fold candidate hint is retained
because real legacy folding still consumes it.

TileCompiler and MLIR share the ordinary `backend::SpineCompiledMemory` owner,
not a virtual dispatch base. ID allocations persist until backend destruction;
plain allocations use matched free callbacks. ID-cache hits read the table
without acquiring the bookkeeping mutex; only allocation/buffer table mutations
are locked, with allocator/free callbacks outside the critical sections.
Callers serialize ID binding setup/shape updates against lookups and launches
that use those buffers; this is not a concurrent mutable-cache interface.
An opaque handle always refers
to that backend's resource object across allocation, free, profile and dump.
Submitted work drains before callable/module destruction, followed by buffers,
IR, graph and constants. EPC selects TileCompiler explicitly and validates whole
graph static I/O; host-only export does not execute device Forward.

The factory target is the assembly point for all concrete executors. The
EP compilation consults a separate lightweight backend capability target; neither
the graph nor common executor links legacy operator implementations or the factory. Plugin
registration records remain backend-independent; only DefaultLegacy installs legacy
plugin execution and capability adapters, which are removed before unload.

---

## 算子执行模型

### 算子定义层

**基类**: `SpineOperator`
**源文件**: `src/backend/default_legacy/spine_operator.h`

每个 ONNX 算子对应一个 `SpineOperator` 子类，实现三个核心虚方法：

| 方法 | 调用时机 | 职责 |
|------|----------|------|
| `Compile()` | 首次编译 | 解析 ONNX 属性，设置输入输出张量，初始化算子 |
| `ReCompile()` | 形状变化时 | 根据输入形状推导输出形状 |
| `KernelDispatch()` | 首次编译 | 创建并绑定计算实现（`SpineComputeDispatch`） |

### 计算分发层

**基类**: `SpineComputeDispatch`
**源文件**: `src/backend/default_legacy/spine_compute_dispatch.h`

`SpineComputeDispatch` belongs only to DefaultLegacy. TileCompiler and MLIR execute
through `src/backend/tile_compiler/` and `src/backend/mlir/`, respectively, with
no SpineOperator or nested executor. TileCompiler is always built; optional
MLIR is controlled by `SPACEMIT_EP_BUILD_WITH_MLIR`. Lowering registries retain
their required link registration independently of the explicit executor factory.

| 方法 | 职责 |
|------|------|
| `Support()` | 判断该实现是否支持当前算子和数据类型 |
| `Dispatch()` | 初始化计算参数（与形状无关） |
| `ReDispatch()` | 更新运行时参数（形状变化时） |
| `operator()()` | 实际推理计算，接收 `SpineComputeContext` 进行多线程并行 |

---

## 运行时基础设施

这里分两层，边界是可链接性：**运行时 core 层**（`src/core/` 中显式列出的运行时源文件，主要为 `spacemit::core`）whole-archive
进 `libspacemit_core.so`，EP、JIT 生成的 region 与独立模型运行时都从这一个 DSO 取同一份实现；
**引擎工具层**（`src/utils/`）由 `spine_utils` 静态库提供，可以使用 absl；ORT SDK
由 `src/frontend/onnxruntime/` 适配层直接使用。
内存规划器源码位于 `src/core/spine_memory_planner.{h,cc}`，使用 `spacemit::storage`，
但仍由 `spine_utils` 编译；它依赖 Abseil，不进入独立 core DSO 或 JIT kit。

core 层的依赖预算是硬性的（只允许 C/C++ 标准库、pthread/rt/atomic/dl、fmt、mimalloc、
`spine_arch_info`）。检查依赖时，核对 `src/core/` 运行时源文件的 include，
包括对内存规划器头文件的引用，再用 `nm -D -C` 查看 `libspacemit_core.so`
的已定义和未定义动态符号。

**core 层**（`src/core/`，命名空间 `spacemit::core`）：

| 模块 | 源文件 | 说明 |
|------|--------|------|
| 内存池 | `memory.h` | 进程级内存服务；`Alloc`/`Free` 是 EP、生成代码 hook 与独立运行时的统一入口。失败返回 `nullptr`（`noexcept`），不抛不崩 |
| SHA-256 | `sha256.h` | bundle 摘要；编译面与运行面共用一份实现 |
| 异常宏 | `spine_exception.h` | `SPINE_THROW_EX` / `SPINE_EXPECT` 的唯一出处（只依赖 fmt） |
| 公共工具 | `cpu_utils.h`、`profiling.h` | 架构信息、profiling |
| 环境配置 | `env.h` | 仅定义环境变量常量；使用方显式包含，不由 `utils.h` 间接提供 |
| 类型与 shape | `include/spacemit_ep_core.h` | 公共 `SpineDType` / `SpineDims` 和使用 int64 累积的 `ShapeSize`；空 shape 表示标量，元素数为 1，不再有内部 `types.h` |
| 聚合头 | `core.h` | 聚合 core 的内存池头；EP 专用模块由使用方直接包含 |
| 执行运行时 | `spine-runtime`（`thirdparty/`） | 统一接管 launch、worker 调度、barrier 与 shared buffer |

**引擎工具**（`src/utils/`）：

通用工具使用 `spacemit::utils`。引擎代码通过 `utils.h` 统一包含常用 STL 和 Abseil
头文件；独立 core、公共 SDK、EPC runtime、kernel 及 cnpy 保留各自最小依赖。
`spine_hash_map` / `spine_hash_set` 是该命名空间内的模板别名，分别对应
`std::unordered_map` / `absl::flat_hash_set`。`SPINE_LOG` 宏在 Debug 下调用
`spacemit::utils::Log`，Release 下不计算日志参数。

| 模块 | 源文件 | 说明 |
|------|--------|------|
| 通用工具 | `utils.h` / `utils.cc` | `spacemit::utils` 中的环境解析、dump 路径、线程亲和性、浮点比较、文件名处理、十六进制转换、向上整除/对齐、容器别名及日志实现 |
| 内存规划器 | `src/core/spine_memory_planner.h` / `.cc` | `spacemit::storage` 中基于时间区间的缓冲区复用优化求解器（Buffer/Gap/Lifespan/Window 建模），依赖 absl，由 `spine_utils` 提供 |
| NPY 工具 | `cnpy.h` / `cnpy.cc` | 图张量 dump 的 NPY 读写，位于 `cnpy` 命名空间，由 `spine_utils` 提供 |
| 节点辅助 | `node_helper.h` / `node_helper.cc` | `spacemit::utils` 中的 `NodeAttrHelper`、`AutoPadType`、卷积/pooling padding 计算，以及 DefaultLegacy、Default 和 TileCompiler 共用的 `IsInt8HpRequantScaleSafe` |

原生 dense/conv 调度统一使用同步拷贝；core DMA 实现、legacy 异步占位接口与无效配置已删除。

公共 `spacemit_ep_core.h` 定义唯一的 `SpineDType` 和 `SpineDims`，引擎及插件直接使用，
不再保留 `memory::data_type` / `memory::dims` 包装。dtype 编号 0–16 保持不变，追加
FP8 E5M2/E4M3 和 INT4/UINT4。`SpineDTypeToString` 提供名称；`SpineDTypeByteSize` 对
没有整字节元素宽度的类型返回 0，严格存储计算使用 `SpineDTypeToBytes` 并在这种情况下抛错。
新增类型名称不扩大算子、插件输出或 EPC manifest 的支持范围。`SpineDims` 是
`std::vector<int64_t>` 的别名，动态维标记为 `kSpineDynamicDim`。未使用的 `format_tag`
与 `SpineTensor::Format` 已删除。

内存分配类型仅有 `Default=0` 和 `MMZ=2`；旧编号 1 仍按未知类型拒绝。
未实例化的 `TCMMemoryPool` 已删除；worker scratch 仍由 spert launch context 提供。

---

## 公共 API

EP 以标准 ONNX Runtime plugin 方式加载，不再导出任何自定义 C API。

### 加载与注册

```cpp
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env);

Ort::SessionOptions session_options;
spacemit::AppendSpacemiTEpToSessionOptions(
    env, session_options, {{"SPACEMIT_EP_INTRA_THREAD_NUM", "4"}});
Ort::Session session(env, "model.onnx", session_options);
```

辅助函数依次使用 `RegisterExecutionProviderLibrary`、`GetEpDevices` 和
`SessionOptionsAppendExecutionProvider_V2`。每个环境只注册一次动态库，再为各个 session
选择名称精确等于 `SpacemiTExecutionProvider` 的设备。注册错误（包括重复注册）直接由 ORT 抛出。

### 导出符号

| 符号 | 用途 |
| --- | --- |
| `CreateEpFactories` | ORT 加载库时调用，返回 `OrtEpFactory` |
| `ReleaseEpFactory` | ORT 卸载库时调用 |

EP 不链接 `libonnxruntime`，也不引用 ORT 内部 C++ 符号。
ORT 在调用 `CreateEpFactories` 时传入 `OrtApiBase`，EP 通过它获取公共 API 表。

### Session 配置

注册与设备追加沿用 ORT 默认的内存模式、内存复用、CPU allocator 和线程行为，
不会自动改写 QDQ 或 spinning 配置。需要调整 session 时，调用方使用标准
`SessionOptions` API；EP 自身的参数通过 `AppendExecutionProvider_V2` 传入。

### Python

```python
import onnxruntime as ort
import onnxruntime_ep_spacemit

ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
devices = [device for device in ort.get_ep_devices() if device.ep_name == onnxruntime_ep_spacemit.get_ep_name()]
if not devices:
    raise RuntimeError("SpacemiT EP reported no usable device")
options = ort.SessionOptions()
options.add_provider_for_devices(devices[:1], {})
session = ort.InferenceSession("model.onnx", sess_options=options)
```

Python 包仅提供动态库路径与 EP 名称查询，不改写 ORT 全局接口。配置 session 前只需注册一次。
使用 `add_provider_for_devices` 后，不要再向 `InferenceSession` 传入 `providers` 或
`provider_options`，这些参数会覆盖 `SessionOptions` 中已经配置的 EP。

## Default shared PIR execution

`SPACEMIT_EP_IMPL_BACKEND=default` selects
`operator_impl::SpineDefaultGraphExecutor` for the complete imported graph.
It bypasses the legacy Transformer and owns the PIR lifecycle directly. There
is no composite wrapper, synthetic node, execution-plan adapter or nested
executor. OperatorItem dispatch methods receive `NativeKernelOptions` and
`Predict(worker_id, worker_num, context)`, without a legacy compute context.

The importer keeps ONNX Runtime Graph → channel-last SpineGraph → PIR. Both
Default and TileCompiler import SpineGraph activations as NHWC/NWC/NDHWC by
default. Explicit source-layout attributes remain authoritative. `FrontendOptimizer::Optimize` calls
the complete `RunPassesFrontendCommon` and then the shared
`RunPassesTargetSpecialization`; it has no separate pass list or native QDQ predicate.
Default enables the Stage2 inplace ConvAdd pass after specialization and
activation fusion, before init/forward separation. TileCompiler leaves this
pass disabled. Clip QDQ and activation fusion remain shared.
OperatorManager registers exact `pd_op.*` names only, including specialized
algorithm ops. `OperatorItem::OpType()` returns that name unchanged. ONNX names
and attribute spellings are resolved by the importer; source domain/opset are
diagnostic provenance, not post-import dispatch keys. SpineNode-backed item
fixtures follow the same canonical operation/attribute contract.

The frontend and CINN remain separate CMake targets, with `paddle_frontend`
linking `paddle_cinn` for the shared Stage2 implementation.

| Phase | Responsibility |
|---|---|
| Compile | Import, optimize, materialize required output copies, then analyze tensor layout/storage recipes once |
| ReCompile | Infer current shapes/padding, resolve fixed layout/offset recipes and cache physical run geometry |
| KernelDispatch | Instantiate every executable PIR op, plan persistent prerun storage, initialize/execute prerun once, then initialize runtime dispatches |
| KernelReDispatch | Update existing dispatch geometry/scheduling/workspace and lifetime-based runtime storage groups; retain kernels, blocks and immutable packed constants |
| Launch / Predict | Validate current caller roots, update their dependent views, execute the prebuilt non-alias item sequence |

Static-only patterns test their own applicability. Unknown dimensions leave a
shape-dependent candidate unspecialized; they do not reject an otherwise valid program or stop
optimization of concrete neighbors. Known-invalid attributes, types, geometry
and dominance still fail. TileCompiler's static shape requirement belongs at
its lowering boundary. Default consumes the shared algorithm operations directly. Dense
specialization of constant-weight algorithms requires fixed weight/reduction dimensions; activation
batch, spatial and MatMul row extents may remain symbolic. Runtime MatMul has
no constant weight and permits symbolic M/N/K and broadcast batch extents. Unlowered dense
operations cannot select a hidden private packing implementation.

Current algorithm consumers include Conv1D/2D/3D im2col MMT4D, expanded Conv2D MMT4D,
rank-specific DirectConv1D/2D, depthwise Conv, constant/runtime-RHS MatMul and specialized Pool2D. These
consume the declared packed layout and block attributes, never reinterpret
packed weights as OIHW. Rank-specific pack operations retain the same grouped
blocked layout and reduction order [spatial..., IC]. Existing dispatch scheduling, MN/NM
ordering, DDR/TCM workspace and packed-A caching remain execution concerns.
Default also consumes shared `pd_op.attention` through its existing contrib
whole-operator core. The dispatch freezes dtype, head/scale attributes and the
executor-selected architecture/VLEN, while redispatch updates concrete geometry
and actual internal byte-stride descriptors. A metadata-only POD site borrows a stable,
immutable architecture/VLEN/dtype-keyed kernel tuple; it contains no tensor bases
or payload buffers. Run snapshots those descriptors on the stack and reads current
OperatorItem base pointers directly, preserving caller output binding and the
original Spert worker/shared-scratch launch. The public contrib runtime ABI is
unchanged. Default's `source_name`, `source_domain`, `source_opset` provenance
fields are diagnostic metadata accepted by Attention inference, never serialized
as whole-operator semantic attributes.

Ordinary Conv, expanded Conv, constant MatMul and runtime MatMul have separate
compute dispatch implementations. Runtime MatMul reads both current input
payloads, packs into executor-owned per-worker workspace and uses the shared
dense schedule/TCM policy. Batch axes broadcast right-aligned; FP32/FP16 and
fixed per-tensor signed INT8 use retained SPE matrix kernels. Default's scoped
QDQ binder admits runtime RHS with nonzero scalar zero points in the F32 real
domain; TileCompiler keeps floating-only equal-batch lowering. No runtime weight
payload is retained as a prepared constant. Ordinary Conv uses outloop im2col when N threads or N loops
reuse A: all workers produce disjoint rows of an invocation-owned `[G,M,K]`
matrix, then synchronize before GEMM. An idle GEMM worker still participates.
With one N partition it uses tile-local inloop im2col; pointwise packing needs
neither. The bounded packed-A cache only avoids re-packing. Expanded Conv uses
its own fused im2col-pack and MN traversal over complete output rows. Its tile
scoring uses output pixels and the actual epilogue footprint, then rounds the
selected M tile to complete rows and rechecks physical A/TCM capacity. Complete
M blocks pack directly from the external C4 input only when W pitch equals
logical C bytes and the access window stays within the current image. Other
input pitches and partial M blocks use bounded initialized window staging.
Direct1D tiles width and may reuse an existing 1xKW Direct2D kernel; Direct2D
tiles height. IME1 INT8 3x3 stride-two and IME2 FP16 3x3 stride-one/two
Direct2D use proven compact logical row pitches. Their terminal read span
grows with KC; only unstored M lanes consume reads beyond the logical payload.
TCM may place A before B and borrow the following read-only weight bytes for
that span, while A/B/metadata writes remain disjoint. DDR fallback retains an
independent guard. Other Direct contracts retain their physical tail panels.
Tile scoring and execution use the same explicit placement callback and score
A/B residency independently. If B cannot fit, A may use the otherwise idle TCM;
when B stays in DDR, MN avoids repacking A across N without adding B copies.
Only the compact-row contract enables the new cache: with resident A and
multiple M/N loops, M-partitioned workers may cache packed A payload in bounded invocation workspace. N-partitioned workers do not each
cache the same complete A section. Cache slots exclude the borrowed read tail
and are rebuilt for every frame, batch and group.
Rank-two im2col uses the existing extension kernels for both compact and pitched
inputs: registered fixed geometries are selected at initialization, with a
runtime-geometry common fallback. Linear M ranges become a leading partial row,
a full-width rectangle and a trailing partial row; producer/barrier ownership
and rank-one/three behavior are unchanged.
The old packed-layout propagation and PostPredictOperator are not reintroduced.

Pool kind/rank classification happens during SpineGraph import and does not
depend on concrete extents. Import emits window average/max or explicit global
types with fixed operand positions; Stage2 adds block attributes and optional
pad preparation to those same types. Only window-to-global equivalence requires
spatial coverage proof. No generic `pd_op.pool2d` is registered or emitted.
Native window pooling partitions batch/output-height first, then width and NB
channel blocks only when rows cannot occupy the workers. Row-table kernels consume
multi-row rectangles. INT8 calls keep each worker's owned channels together to
avoid rescanning an NHWC slab per NB block; floating average retains NB call
blocks, separates padding from interior and rebases
interior row pointers to satisfy the kernel's zero-origin fast-path contract.
Public runtime-tap kernels slide across complete interior runs while keeping edge
windows separate. ReDispatch sizes each worker's metadata for its maximum row slab;
runtime calls with fewer workers still respect that capacity. Shared scratch is used
when it fits, otherwise the externally planned workspace holds the tables without
copying activation data. Dynamic-channel padding uses external runtime workspace
when needed, without changing the prerun sequence.
Views use canonical Reshape, range Flatten, Squeeze, Unsqueeze and Assign schemas;
ONNX attribute/name translation belongs to import. Ordinary same-type Binary
uses one dispatch class; Quantize and Dequantize have separate dispatch files.
Binary redispatch coalesces adjacent dimensions only when both input mappings
and the independent output mapping remain valid. Complete tensors and true global scalars use
flat worker spans; other broadcasts retain their row/column boundaries. INT8
FP32 bridges additionally bound each span by their planned scratch capacity.
Compact Unary and per-tensor Q/DQ retain flat spans. A shared physical-row
schedule batches pitched values into rectangles with independent input/output
pitches, the largest common contiguous column suffix, and outer-gap boundaries.
Worker fragments and per-axis Q/DQ encoding boundaries remain intact. Keeping
column widths also preserves native INT8 unary's width-dependent selection.
The unary FP32 bridge decodes/scatters rectangles but runs its compact FP32
operation as one flat row. Noncompact Requantize gathers a bounded byte rectangle
into worker TCM/workspace, invokes its existing conversion with rows=1, then
scatters the result. A single row or a row larger than the bounded capacity uses
the original direct call. This preserves the FP32 arithmetic rather than
activating the legacy RVV four-row FP16 path; no kernel or public ABI changes.
Split, Concat and Slice have independent native items and byte-preserving
1/2/4-byte dispatches. Split uses the multi-output interface, Concat uses
variadic input slots, and Slice consumes imported constant bound attributes.
Copy-mode scalar/RVV functions are selected once; scheduling derives physical
source/destination runs from the current shape and byte strides. Run consumes
the shared bases directly and leaves pitch holes untouched. Copy-mode Concat
caches each destination section as a physical view and uses the same rectangle
schedule with memcpy2d, including batches separated by outer pitch gaps.
Constant Concat reuses the existing module_init preparation policy.
Permute redispatch proves physical matrix-axis collapse and caches independent
input/output row and batch pitches. Such pitched matrices retain native DDR/TCM
transpose kernels; other layouts retain the coordinate-copy fallback.

`OperatorManager` maps each operation type to its concrete OperatorItem class.
Each executable PIR operation, including weight copies and preparation kernels,
gets one instance; alias-only views and admitted Split/Concat items have no
data dispatch and remain outside the executable sequence. Unary/Binary retain family classes;
Conv and other algorithm/preparation operations use explicit per-op creators,
not a generic AlgorithmItem switch. Module/init and yield are structural
containers/exports rather than compute operations.

`OperatorItem` uses `void* ir_handle` and `IRHandleType` to distinguish SpineNode
and PIR Operation. IRAdapter alone interprets IR; dispatches use typed
attributes and stable borrowed `SpineMemref*` lists. The composite owns each
descriptor and its shape/byte-stride metadata. Redispatch caches the validated
physical layout; Run reads current bases without rebinding or changing metadata.
The Default-private `src/backend/default/tensor_layout.h` owns the checked
layout type in `spacemit::operator_impl`; it is not a core interface.
Each buffer record holds one layout whose shape/stride arrays back its stable
memref. ReCompile resolves the compiled recipes before updating forward records,
then moves the validated layouts into those records rather than keeping a second
resolved-layout cache. It does not construct an intermediate compact layout.
Module-init body records remain compact.
Whole-graph inputs and outputs remain fully compact. Internal values require a
contiguous final C axis; W/H/D/B may carry independent positive, element-aligned
byte pitches covering the complete physical inner span. Unit-axis pitches are
normalized and empty tensors address no storage. Spatial kernels require
explicit channels-last layout. Zero-input literals and
multiple-output preparation operations use explicit output-spec vectors.

Stage2's `pd_op.module_init` contains a dependency-ordered constant closure.
Default reuses the shared purity/constant-input rules, creates preparation
items for its body, and binds `cf.yield` to persistent result records. These
records are excluded from the runtime memory plan. Preparation runs once inside KernelDispatch with
scalar/RVV, one worker and no TCM, before runtime kernel selection; Predict and
ReCompile never repeat it. This covers constant bias DQ, literals, copies,
weight packing, column correction/scale and two-output HP preparation.
`pd_op.full_int_array` is a preparation literal rather than a private frontend
initializer rewrite. Unsupported preparation operations fail explicitly.

`src/backend/default/impl/operator_dispatch.h` defines ComputeDispatch and
declares every `Create*Dispatch` factory; declaration-only per-op dispatch
headers are not retained. Kernel, geometry and scheduling helpers keep their
own headers.

ComputeDispatch has construction, ReDispatch, WorkspaceBytes and const Run.
There is no Prepare, PreparationKey, persistent-size request or Bind layer.
Dispatches own kernel selection, scalar settings and geometry only. Packed
weights, encodings, bias/correction arrays and constant pad tensors belong to
the imported context or the externally planned prerun storage. OperatorItem
borrows those records without another payload snapshot. Constant
bindings cannot change storage or geometry after initialization; their external
owner keeps their contents immutable.

Run takes the item's own `const vector<SpineMemref*>&` inputs and
`vector<SpineMemref*>&` outputs. Operand/result slots are fixed at item creation;
Run relies on the initialization/scheduling checks for arity and directly indexes
known slots. Optional operands and invocation-dependent storage checks retain
their operation semantics. Workers read these shared lists and descriptors
without rebuilding pointer arrays or rebinding storage. Group/channel tails and TCM
transfers use the declared per-invocation workspace, not a persistent private
prepack buffer. Scalar Clip bounds can be captured at initialization; per-axis
Q/DQ encoding is read from the external tensor. The aligned K-row pad required
by tail pack kernels is an explicit prerun fill value. ReCompile does not
rebuild, recopy or mutate these constant tensors.

KernelDispatch plans prerun outputs in persistent memory in dependency order.
Immediately after CompileProgram finalizes PIR, the Default-local
`tensor_layout_plan.{h,cc}` analyzes canonical storage owners, slice recipes,
exact views, external ownership and member lifetime unions once. ReCompile
resolves numeric shape, byte pitches, offsets and spans after InferShape.
KernelReDispatch allocates the compiled owner groups and caches dispatch geometry;
it does not reconsider zero-copy admission. Dynamic unknown extents are never
used as evidence of dimension equality. Unprovable dynamic reshapes retain a
materializing item. Shape-only views preserve physical chunks and final-axis
contiguity; ConvAdd preserves the residual's exact mapping and protects all
old-version readers. Shared PIR/TileCompiler alias semantics remain unchanged.

Forward Split/Concat can introduce shared storage only on the normalized first
or final logical PIR axis (including negative aliases). Split creates offset
views with inherited pitches. Concat assigns the destination before its earliest
producer runs and propagates disjoint destination slices backwards to producer
outputs. Multiple readers are allowed; an existing complete Split partition can
be rejoined without moving its data. A channel slice keeps its parent's outer
pitches and writes only its logical channels. Unconstrained allocations remain
compact. No padding policy or implicit compaction adapter is introduced.

Admission is deterministic and transactional per operation. A failed candidate
restores only the recipes it modified, rather than copying the entire plan. External input or
immutable relocation, repeated/conflicting producer destinations, independent
caller outputs, unrepresentable views and overlapping live versions keep the
existing copy path. Explicit Copy remains a materialization boundary, including
copies already inserted by the shared frontend for graph outputs. Region proofs
distinguish disjoint channel slices from intersecting enclosing address spans;
every executable input/output pair is proven disjoint except ConvAdd's exact
residual mapping. Executor-managed dispatches use this validated entry contract;
independent dispatch callers retain conservative runtime overlap validation.
This distinction also applies to forward Copy between disjoint channel slices;
its enclosing address spans may overlap even though its logical regions do not.
Kernels must accept element-aligned slice bases and independent pitches, and
store only logical elements, including partial channel/vector tails.

Runtime allocation uses aligned offsets in 8 MiB groups, dedicated oversized
blocks and deterministic lifetime reuse. Owner lifetimes start at the earliest
member producer and end after the last member reader; members can have unequal
logical sizes and nonzero offsets. Physical span containment is checked when
resolving each shape. Internal bases are assigned and validated once per memory
plan. Graph inputs/outputs remain compact and caller-owned; a writable group can
anchor in its single caller output. Predict updates only boundary roots and
precomputed external dependent views. Both input and output port ranges must
be disjoint from cached runtime/prerun owned block capacities, including retained
arena tails; rejection occurs before worker launch. It does not rebuild
TensorLayouts or scan all internal buffers. Empty views avoid null-pointer arithmetic. Every SSA value
retains one stable descriptor shared by all readers. Workers never mutate these
records; TCM addresses come from the current execution context.

The shared frontend can produce composite operations whose native consumers
have not yet been migrated. Such operations fail explicitly at registration;
frontend reuse does not imply complete native coverage. See
[Default coverage](supported_operators.md#default-迁移范围) and
[shared frontend contracts](tile_compiler/frontend_canonicalization.md#shared-frontend-and-stage2-for-default).
