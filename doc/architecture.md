# SpacemiT-EP 架构

SpacemiT-EP 通过 ONNX Runtime 的公开插件接口接收模型分区。Default 执行专化后的 PIR，
TileCompiler 将 PIR 编译成目标代码。EPC 默认用 TileCompiler 生成 bundle，也可选择 MLIR，
由独立运行时在部署进程中加载和执行。

- 跟踪一次推理，先看 [ORT 回调](#推理回调)，再看 [Default 的计划切换](#动态形状缓存)或 [TileCompiler 的生成模块](#tilecompiler-与编译型执行器)。
- 实现算子时查阅 [Item 与 dispatch 的分工](operator_development_guide.md#固定选核与几何更新)。构建、部署和复现步骤见[开发指南](development.md#测试)。

## 产物与模块边界

| 产物 | 职责 | 源码入口 |
| --- | --- | --- |
| `libonnxruntime_ep_spacemit.so` | ORT 插件，负责设备注册、图导入、分区和后端执行器装配。 | [EP 构建目标](../src/CMakeLists.txt) |
| `libspacemit_core.so` | 公共内存分配、SpeRT、kernel artifacts 和整算子运行时。EP、生成代码和 EPC runtime 共用此 DSO。 | [core 构建目标](../src/spine_kernel_ext/CMakeLists.txt) |
| `epc_cli` | 通过 ORT 和所选编译后端将完整的静态模型导出为 EPC bundle。 | [EPC 编译工具](../tools/epc_cli/) |
| `libspacemit_epc_runtime.so` | 独立加载和执行 EPC bundle。运行依赖为 core 和系统库，面向 C、C++ 及 `spacemit_epc` Python 包。 | [EPC runtime 构建目标](../src/epc_runtime/CMakeLists.txt) |

主工程使用安装好的 ORT SDK 构建 EP 和工具。EP 通过加载方传入的 `OrtApiBase` 调用 ORT 公共
API，工具直接链接 ORT。`spine_frontend_onnxruntime` 静态目标包含 ORT 图导入器，
`spine_frontend` 按 Default 的能力表判断节点是否可接管。`spine_framework` 提供语义图、分区和执行器基类。
具体后端由 `spine_backend` 的工厂装配。
[主工程配置](../CMakeLists.txt) · [前端构建](../src/frontend/CMakeLists.txt) ·
[框架构建](../src/framework/CMakeLists.txt) · [后端构建](../src/backend/CMakeLists.txt)

| 模块 | 命名空间 | 边界 |
| --- | --- | --- |
| `src/frontend/onnxruntime/` | `onnxruntime::spacemit` | ORT 工厂、EP 回调、图导入、执行器池。 |
| `src/framework/` | `spacemit::framework` | `SpineGraph`、`SpineNode`、`SpineTensor`、`SpineGraphExecutor` 和有序图端口。 |
| `src/optimizer/` | `spacemit::optimizer` | 保留 SpineGraph 优化 pass。TileCompiler 按需调用图规范化函数。 |
| `src/paddle/frontend/` | `cinn::tile_compiler` | SpineGraph 到 PIR、共享规范化和目标专化。 |
| `src/backend/default/` | `spacemit::operator_impl` | Default 执行器、`OperatorItem`、dispatch、布局和内存计划。 |
| `src/backend/tile_compiler/` | `spacemit::backend` | TileCompiler 执行器、编译工具链、生成代码装载与运行回调。 |
| `src/contrib_ops/` | `mlir::speir::speoperator` | 编入 core，向 Default 和 TileCompiler 提供共享整算子实现。 |
| `src/epc_runtime/` | `spacemit::epc` | bundle 校验、模型状态与运行 context。 |
| `src/core/`、`src/spine_kernel_ext/` | `spacemit::core` 等 | 公共运行时、硬件能力与扩展内核。 |

`default` 是缺省执行后端，`tile_compiler` 是编译后端。MLIR 是可选构建路径。
可选的 `spine_llm` 通过 `SPACEMIT_EP_BUILD_WITH_LLAMACPP` 构建，其中 vision 路径直接使用 ORT SDK。
[配置参数参考](configuration_reference.md) · [LLM 构建](../src/llm/CMakeLists.txt)

算子插件仅保留[注册接口](../include/spacemit_ep_plugin.h)、[加载器](../src/framework/spacemit_plugin_loader.cc)
和[注册表](../src/framework/spacemit_plugin_registry.cc)源码。它们与 ORT 的 EP 插件入口独立。
EP 不加载算子插件，注册内容不参与图分区、后端校验或执行。安装包不提供算子插件头文件和动态库符号。

## ORT 插件与执行

`CreateEpFactories` 和 `ReleaseEpFactory` 是 ORT 的工厂入口。应用通过
`RegisterExecutionProviderLibrary` 在每个环境注册一次插件。工厂提供 CPU 设备，应用从该环境取
`SpacemiTExecutionProvider` 设备并添加到各 Session。EP 向 ORT 声明首选 NHWC 布局。
C++ 帮助函数 `AppendSpacemiTEpToSessionOptions` 会在缺省时启用 INT8 QDQ 并关闭 ORT intra-op、inter-op
spinning。Python 的 `onnxruntime_ep_spacemit` 提供库路径与 EP 名称，SessionOptions 由调用方设置。
[工厂入口](../src/frontend/onnxruntime/spacemit_ep_lib_entry.cc) ·
[C++ SDK](../include/onnxruntime_ep_spacemit_env.h.in) ·
[Python 及参数示例](configuration_reference.md#ort-sessionoptions)

```mermaid
flowchart TD
    O["ORT 图"] --> C["GetCapability<br/>按 Default 能力判定、分区与子图自洽检查"]
    C --> F["ORT 生成 fused subgraph"]
    F --> V["Compile<br/>导入完整 SpineGraph 并校验所选后端"]
    V --> P["每个分区的执行器池"]
    P --> S["绑定输入并编译具体执行器"]
    S --> D["Default<br/>PIR 专化与原生 dispatch"]
    S --> T["TileCompiler<br/>PIR 专化与生成代码"]
```

### 分区和编译

1. `GetCapability` 用公开 ORT 图 API 导入候选图。前端接管不区分具体执行后端，统一由 `SpineOpManager`
   直接复用 Default 能力判定（`IsDefaultNodeSupported`，并保留配置中的按算子类型/节点名禁用过滤）
   评估候选节点，`GraphPartitioning` 依据 producer/consumer 边分组并计算分区分数。
   若原图被切分为多个分区，`GraphPartitioning` 内部会对每个分区的诱导子图迭代复核自洽性，将因分区边界丢失邻居依赖
   （如常量权重 DQ 链路或 `MatMulInteger` 融合链被切开）的节点退回 ORT CPU EP 并重新分区，
   同时保持商图无环。带隐式捕获的图留在 ORT 执行。ORT 节点句柄在本次回调内用于报告分组。
2. `SpacemitEp::DoCompile` 从实际 fused graph 重新导入，记录原图指纹，
   调用 `CheckAndLegalizeGraph` 执行当前所选后端的校验与合法化，再建立输入输出绑定。
   已入区的节点如果被所选后端（例如 `tile_compiler`）拒绝，
   EP 将后端、节点名和算子类型写入编译错误。
3. 普通 Session 的每个 fused node 配置一个 `OrtExecutorPool`。池中的副本各自持有图和可变运行状态。
   `SPACEMIT_EP_IMPL_BACKEND` 固定这些副本的实现，`SPACEMIT_EP_INTER_THREAD_NUM` 指定副本数，
   `SPACEMIT_EP_INTRA_THREAD_NUM` 指定每个副本的 SpeRT worker 数。两者由 EP 独立于 ORT 线程池配置。
   x86 EPC 只编译路径在此阶段立即编译单个副本。

[EP 回调实现](../src/frontend/onnxruntime/spacemit_ep.cc) ·
[图分区](../src/framework/spine_graph_partitioning.cc) ·
[算子能力表](../src/frontend/spacemit_op_manager.cc) ·
[后端工厂](../src/backend/spine_executor_factory.cc) · [ONNX 后端支持表](supported_operators.md)

### 推理回调

```mermaid
sequenceDiagram
    participant O as ORT
    participant E as EP 回调
    participant P as OrtExecutorPool
    participant R as 后端执行器
    O->>E: Compute
    E->>P: 获取执行器副本
    E->>R: BindInputs
    E->>R: Compile
    R-->>E: 返回具体输出元数据
    E->>O: 请求按具体 shape 分配输出
    E->>R: BindOutputs
    E->>R: Predict
    R-->>E: 等待运行完成并返回状态
    E->>P: 归还副本
```

`SpineGraphExecutor` 统一持有完整子图、有序端口、稳定的 I/O 描述符和通用线程、硬件及 profile 配置。
这里的 `Compile` 是 **每次推理** 都会调用的后端入口，与 ORT 创建分区时的 `SpacemitEp::DoCompile` 分开。
它必须在 ORT 申请输出之前确定本次输出的 dtype 和 shape。相同输入签名也可能换一组缓冲区，
因此每次仍需绑定 I/O。一个执行器副本同一时刻只服务一次请求，正常和异常路径均归还给池。
[执行器基类](../src/framework/spine_graph_executor.h) ·
[副本池](../src/frontend/onnxruntime/ort_executor_pool.h)

## 图表示与 DLPack 边界

| 类型 | 职责 |
| --- | --- |
| `SpineGraph` | 保存拓扑、端口、initializer 和源模型 IR、opset 信息。 |
| `SpineNode`、`SpineTensor` | 保存 op type、域、属性、输入输出槽和 tensor 的 producer/consumer 关系。Tensor 的运行时元数据优先于声明元数据。 |
| `SpineTensorInfo` | framework 内部拥有型元数据。保存 `DLDataType`、shape 与可选的元素 stride，逻辑元素个数和字节数由元数据计算。 |
| `SpineGraphIOTensor` | 持有图端口元数据并借用缓冲区，发布地址稳定的 `DLTensor`。借用的 shape 到端口的下一次重置、清除或销毁为止。 |
| `SpineTensorDesc` | EPC 使用的借用描述，包含名称、逻辑字节数、对齐和 `DLTensor mem`。 |

导入器保留可选端口的缺省状态、零长度轴、逻辑标量、未知秩和符号维。`SpineTensor::HasKnownRank()`
区分无 shape 的未知秩和有 shape 且无轴的标量。`SetDim({})` 明确设置标量。运行时形状优先于显式形状，
随后才是 ONNX 声明。标量有一个元素，`[1]` 有一个轴，`[0]` 与 `[2,0,3]` 的逻辑字节数为零。输入和输出顺序来自 fused node 的端口 API，ORT 句柄的生命周期止于适配层。
[ORT 图导入器](../src/frontend/onnxruntime/ort_graph_importer.cc) ·
[图与端口定义](../src/framework/spine_graph.h)

SpineGraph 持有 initializer 的 ONNX payload，图副本共享不可变存储。ONNX typed-field initializer
在加入图时规范化成原始字节。可覆盖 initializer 保有运行时输入槽，调用方提供缓冲区时使用调用方数据，
缺省时使用图持有的初始值。执行器由有序端口表建立运行时绑定清单，保留原端口索引。
PIR 导入时将不可变常量的字节复制到执行器的前端常量上下文，后续绑定从该上下文借用数据。
[公共端口绑定](../src/framework/spine_graph_executor.cc)

图、PIR 和执行器端口区分逻辑 BOOL 与 UINT8。旧调用方可以在已知 BOOL 端口绑定 UINT8 缓冲区，
执行器在绑定时使用 BOOL 视图，保留调用方的描述符。UINT8 端口要求 UINT8。

框架的图端口使用 CPU device 0 和零 `byte_offset`。`DLTensor::strides` 为 `nullptr` 表示连续行主序，
显式 stride 以元素为单位且须符合端口的连续布局。Default 内部可有带间距的视图，使用字节 stride 规划 dispatch。
`SpineTensorDesc::bytes` 表示逻辑大小，内部物理跨度由布局计划计算。
公共的 `SpineDims`、`kSpineDynamicDim` 和 `ShapeSize` 定义在 `spacemit_ep_core.h` 的 C++ 部分。
[公共 DLPack 定义](../include/spacemit_ep_core.h)

## 共享 PIR 前端

Default 和 TileCompiler 使用 `SpineGraphImporter` 将同一套 SpineGraph 语义转换为 PIR。
导入器解析 ONNX 名称、属性、布局和不可变 shape/axes 输入。空间算子按源域与布局属性确定轴角色，
执行时可转换为 NWC、NHWC 或 NDHWC。源 ONNX 节点的名称、域和版本用于诊断。
导入器按图顺序从 SpineGraph 读取不可变初始化器，可覆盖的默认值保留为运行期输入。
`TensorDataContext` 统一持有参数顺序、来源名和原始字节，折叠常量也使用同一套登记接口。
两端保留各自的源图预处理、推形时机和运行期绑定。注册、属性和形状推导来自 PIR 方言定义。
[PIR 导入器](../src/paddle/frontend/spine_graph_importer.cc) · [PIR 算子定义](pir_op_def.md)

PassManager 借用一个 `PirGraphContext`，从中读取输入、常量和最新输出引用。重写同时更新全部外部输出槽。
节点来源通过 PIR 结果的非语义 property 传递，生命周期由源图保证。Default 创建 Item 时读取来源，避免污染匹配和 CSE。
前端先运行共享规范化和融合，再由目标专化选择具体算法，显式生成布局转换、打包权重和 epilogue 等操作。
`pd_op.module_init` 封装有依赖顺序的常量准备，运行期使用它导出的结果。
Default 在共享流程上启用自己的 QDQ 模式和符合布局约束的原地 ConvAdd。
TileCompiler 按目标能力与资源条件选择专化和生成代码。静态几何不足时，相关专化规则跳过候选。
Default 更新运行形状时复用已编译的 PIR 和布局关系。
[Default 前端入口](../src/paddle/frontend/frontend_optimize.cc) ·
[目标专化](../src/paddle/frontend/passes_target_specialization.cc) ·
[共享前端与 Stage2](tile_compiler/frontend_canonicalization.md#shared-frontend-and-stage2-for-default)

## Default 执行与内存规划

`SpineDefaultGraphExecutor` 直接执行专化后的 PIR。一个分区可有多个执行器副本。
每个副本独立持有以下状态，切换输入签名时只替换与具体形状有关的部分。

| 生命周期 | 持有者和内容 | 何时更新 |
| --- | --- | --- |
| 首次编译至整体失效 | 执行器持有 PIR、布局和别名关系、SSA 值的 `BufferRecord`、Item、常量和准备结果。每个 Item 保存其固定的端口和目标约束。 | 首次建立。编译或恢复失败后整体丢弃。 |
| 一个输入签名 | `ShapePlan` 记录具体类型、布局、偏移、动态 padding、可执行 Item 的整组 dispatch、内存位置和工作区需求。 | 未命中时生成或覆盖。命中时恢复。 |
| 一个副本的物理存储 | `RuntimeMemoryPlan` 管理中间块，执行器另持有共享工作区。 | 所有签名复用。切换时按需增减块数、扩充容量。 |
| 一次调用 | 从 ORT 借用的 I/O 地址、依赖这些地址的别名、当前 worker 的上下文和临时区。 | 每次 `Predict` 重新绑定，使用到同步执行结束。 |

### 首次编译与执行

1. `CompileProgram` 导入、规范化和专化 PIR，为需要独立存储的图输出插入物化操作。
   `TensorLayoutPlan::Analyze` 确定哪些值共享存储、哪些操作只产生视图，以及每组存储的生命周期。
2. `ReCompile` 把本次输入类型写入 PIR，执行 `kBound` 推形。`UpdateRecords` 解析具体布局和偏移，
   `RefreshOutputs` 发布输出元数据。此时 ORT 还没有提供输出地址。
3. `BindForwardPlan` 首次绑定常量、创建 Item 并依次执行常量准备。随后规划中间存储，
   为每个可执行 Item 创建 dispatch、绑定一次几何，按各 Item 最大需求分配工作区。
   纯视图 Item 保留在图中，跳过计算。
4. ORT 绑定输出后，`Predict` 校验端口容量和重叠关系，更新外部别名，启动 SpeRT。
   同一个 Item 的 worker 共同执行该项，完成同步后才进入下一项，因此相邻 Item 可以复用工作区。

[执行器实现](../src/backend/default/spine_default_graph_executor.cc) ·
[Item 注册](../src/backend/default/operator_manager.cc) · [Item 绑定](../src/backend/default/operator_item.cc)

### 动态形状缓存

缓存按**完整输入签名精确匹配**。每个运行时端口依次写入在场状态，在场时再写入逻辑 dtype、rank 和各维长度。
动态 `Reshape` 的目标若依赖运行时整数输入，还要追加这些输入的长度和值。执行器从目标表达式反查输入，
遇到 `pd_op.shape64` 即停止，因为其结果已经由形状决定。签名和未命中时的推形读取同一份整数快照。
例如数据均为 24 个元素，目标向量均为 `INT64[3]`，值从 `[2,3,4]` 变为 `[4,3,2]` 仍会切换计划。
普通激活值和数据地址不参与匹配。

[`SPACEMIT_SHAPE_BUCKET_SIZE`](configuration_reference.md#常用-provider-options) 是**每个分区的每个副本**保留的最大签名数，
默认 5，包含当前签名。EP 创建时对所有后端都解析并校验该正整数，显式 Provider Option 优先于环境变量。
只有 Default 使用它。各副本独立维护 LRU，某个副本处理过的签名在另一副本上仍可能首次出现。

| 当前请求 | 对 dispatch 的操作 | 形状和内存处理 |
| --- | --- | --- |
| 与活动签名相同 | 直接沿用 | `Compile` 返回，仍绑定本次 I/O。 |
| 命中历史签名 | 换回整组已就绪的 dispatch | 恢复元数据，刷新输出，`Apply` 已存位置，重建别名。跳过推形、布局求解、位置搜索和逐项重绑。 |
| 已有活动计划，新签名且仍有空位 | 以首次绑定的规格调用工厂，创建独立对象。仅对目标形状调用一次 `KernelReDispatch`。 | 执行 `ReCompile`，为新槽 `Build` 并 `Apply`。 |
| 新签名且容量已满，容量大于 1 | 复用最久未使用槽的对象，重绑目标几何 | 重新推形并覆盖该槽的签名、几何和位置。被淘汰的签名再次出现时算未命中。 |
| 容量为 1 且签名变化 | 直接重绑当前对象 | 重新推形，临时计算并应用位置，不保留历史快照。 |

例如容量为 2 时，`A → B → A → C → C → A → B` 的第三次请求提升 A 的优先级，
第四次请求淘汰 B，第五次沿用 C，第六次恢复 A，最后一次重新绑定 B。
`ShapeCacheHits()` 只统计从历史槽恢复的次数，这七次请求的累计值为 `0, 0, 1, 1, 1, 2, 2`。
[对应的 LRU 用例](../test/backend/default/runtime/default_tensor_layout_test.cc)

容量大于 1 时，活动计划的张量元数据和 dispatch 分别由稳定的 `BufferRecord` 与 `OperatorItem` 承载。
切出时 `SaveShape` 移走布局和元素步长，保存 PIR 类型及 `paddings`、`pads`，
`SwapDispatch` 将对象所有权移入槽中。切回时执行相反操作。各槽有独立的 dispatch 对象，
共用常量、物理中间块和工作区。

无论容量如何，若 `Compile` 的任一步失败，`ResetCompiledState`
清空全部计划、命中计数和输出元数据，下一次从源图重新建立，避免执行部分更新的状态。

[输入签名](../src/framework/spine_graph_executor.cc) ·
[配置解析](../src/frontend/onnxruntime/spacemit_provider_factory_creator.cc) ·
[缓存切换验证](development.md#验证-default-动态形状)

### 常量与运行视图

`OperatorManager` 按完整的 `pd_op.*` 名称选择 `OperatorSpec`。Item 借用 Program 中的 op
和稳定的 `DLTensor` 描述符。首次成功绑定后，Item 统一保存并检查有效 arch、VLEN、输入输出数量、
各端口完整 dtype、输入在场状态及常量身份。注册适配器和工厂负责确定首次类型组合是否合法。
算子根据固定属性选核，在 `ReDispatch` 计算布局、调度与资源需求，`Run` 使用本次地址。

`pd_op.module_init` 内的准备 Item 按依赖顺序各执行一次 `Prerun`。准备阶段只保留目标的 scalar/RVV 能力，
使用单 worker 和临时外部工作区。下一项可以读取上一项刚生成的权重或编码。
准备结果存放在持久内存中，前向 Item 借用它，切换形状不会再次打包这些常量。

[共享整算子](tile_compiler/operator_call.md#default-与-tilecompiler-共用的状态)将选择结果、具体几何和本次调用分开。
Default 的 dispatch 持有 `Selection` 和按值绑定的 `Context`。TileCompiler 在每个调用点的
Prepare 中创建本地状态，通过既有 Forward 接口传入运行数据。两者共用计算实现，分别管理工作区。

内部 channels-last 视图要求末轴连续，外层维度可有独立、正值且满足内层跨度的 pitch。
外部端口保持 compact。零长度视图跳过寻址，长度为一的维度按规范化 pitch 处理。
[布局描述](../src/backend/default/tensor_layout.h) · [派发与核接口](operator_development_guide.md#固定选核与几何更新)

### 内存所有者与物化

`TensorLayoutPlan` 在编译时建立所有者、别名和 slice 关系。运行时用具体 shape 解析对应物理范围，
按从最早写入者到最后读者的生命周期合并 owner 的内存需求。多个逻辑视图可以共享 owner，
符合条件的写入组也可直接使用单个调用方输出缓冲区。

- Split 和 Concat 仅在规范化首轴或末轴上引入新的共享存储。Split 计算继承源 pitch 的偏移视图，
  Concat 在 producer 执行前把它们的输出安排到彼此不重叠的目标 slice。
- Reshape 的 view 证明检查物理块和末轴连续性。原地 ConvAdd 要求 residual 的精确映射，
  同时保护仍存活的旧值与外部输出，符号维的占位值不足以证明可复用。
- 别名准入按操作提交。遇到冲突的目标、不可移动的输入或常量、无法证明的重叠时，保留物化路径。
  不相交的通道 slice 可具有相交的外接地址跨度，规划器按逻辑写入区域证明其互斥。
- `RuntimeMemoryPlan::Build` 按布局组顺序记录 owner 的实际跨度和半开生命周期，
  计算逻辑块大小和相对偏移。`Apply` 在绑定前核对数量、跨度及生命周期，按需扩容或释放物理块，
  用当前基址写回各 owner，零长度项写空指针，随后重新解析内部别名。
- 运行期缓冲区按 owner 分配和复用。每次调用更新边界端口和预先记录的外部依赖视图，
  并在 launch 前校验 I/O 与执行器分配容量的关系。

`TemporaryBytes()` 和 `TemporaryBlockBytes()` 给出活动计划的逻辑块需求，物理块可能保留更大容量。
`WorkspaceBytes()` 在执行器上给出已保留的工作区容量，在 Item 上给出该项当前的需求。
这些值都不能单独代表进程 RSS。增加缓存容量主要增加每个签名的元数据和 dispatch 状态，
实际常驻内存还受请求顺序、块扩容和并发副本数影响。

[内存布局计划](../src/backend/default/tensor_layout_plan.cc) ·
[位置构建与应用](../src/backend/default/runtime_memory_plan.cc) ·
[前端 alias 与存储契约](tile_compiler/bufferization.md)

## TileCompiler 与编译型执行器

TileCompiler 在具体输入 shape 上编译分区。生成端执行前端优化与目标专化，然后分析轴角色、
划分 fusion group、选择 tile、进行 bufferization，并依照 kernel ABI 发射代码。
调度结合 DDR/TCM、目标内核能力、工作区预算与 worker 划分。执行器在形状签名相同时复用生成模块，
遇到签名变化时返回编译错误。

EmitC 产物包含共享头、Init 源和 Forward 源。JIT 从匹配的 `ccpkg` 取目标架构、内核构件、
DLPack 头和 core 库。Init 准备常量和上下文，Forward 通过生成 ABI 绑定运行输入输出，
在 SpeRT stream 上执行并等待完成。x86 EPC 交叉编译时，Host Init 在构建主机执行，
Device Forward 编译为部署架构的代码。
[TileCompiler 执行器](../src/backend/tile_compiler/spine_tile_compiler_graph_executor.cc) ·
[TileCompiler runtime](../src/backend/tile_compiler/spine_tile_compiler_runtime.cc) ·
[编译器设计](tile_compiler/README.md) · [JIT 与内核 ABI](tile_compiler/operator_call.md)

可选的 MLIR 后端在进程内构建 IR，调用外部工具降低、翻译和链接，按受支持的具体签名重新生成模块。
两个编译型 EP 执行器共用 `SpineCompiledMemory` 实现，分别持有各自的内存所有者，处理
按 ID 复用的分配和成对释放的普通分配。启动的工作完成后再释放模块、缓冲区和其引用的 IR 状态。
[MLIR 执行器](../src/backend/mlir/spine_mlir_graph_executor.cc) ·
[编译型内存管理](../src/backend/spine_compiled_memory.h)

## EPC 编译与独立运行

`epc_cli` 默认采用 TileCompiler，`--backend spine_mlir` 选择 MLIR。编译时禁用 ORT 的 CPU fallback，
要求导出一个覆盖整图的分区，并校验固定的正秩、正轴长 I/O。TileCompiler 在编译端预处理常量，
MLIR 导出原始常量并在目标端绑定。原生 RISC-V 编译在发布前
还通过 ORT 执行一次 warm-up，x86 交叉编译在校验 Forward 的目标 ELF 后发布。

| 文件 | 用途 |
| --- | --- |
| `model.so` | 目标端生成 Forward、ForwardPrepare 和生成 ABI 标记。 |
| `model.json` | 版本、目标、grid、内存几何、I/O 描述和产物摘要。 |
| `weights.safetensors` | 后端导出的常量 arena。零常量模型可省略此文件。 |

部署时，`SpineModel::Load` 解析 manifest、检查产物和目标兼容性、加载 `model.so` 并绑定常量。
目标端按 SONAME 解析 core。权重默认只读映射，各 `SpineRunContext` 共享模型持有的常量表，
各自持有中间 arena、指针表和整算子 site。创建 context 时调用 ForwardPrepare，后续每次 Run 绑定
本次 I/O，取得与编译时 `grid_size` 相符的 SpeRT 核心数后执行 Forward 并等待完成。
多进程可从同一 bundle 分别加载模型和创建会话。每个 context 一次由一个调用者使用。
[模型加载](../src/epc_runtime/spine_model.cc) ·
[运行 context](../src/epc_runtime/spine_run_context.cc) ·
[EPC 格式与生命周期](tile_compiler/spine_epc_runtime.md)

### 公共 SDK 和 ABI

| 接口 | 入口与版本 |
| --- | --- |
| ORT EP | `CreateEpFactories`、`ReleaseEpFactory`。使用安装 SDK 的公开 ORT 插件接口。 |
| EPC C/C++ | [`spacemit_epc.h`](../include/spacemit_epc.h) 提供 C 适配层 ABI **2**。`SpacemitEpcAbiVersion` 检查版本，`SpacemitEpcCreate` 和 `SpacemitEpcDestroy` 管理会话，`SpacemitEpcGetInfo` 查询 I/O 数量和 grid，`SpacemitEpcGetTensorInfo` 查询元数据，`SpacemitEpcRun` 接收连续的 `DLTensor` 数组。C++ 的 `SpineModel`、`SpineRunContext` 位于 `spacemit::epc`，`SpineModel::Info()` 输出模型信息。 |
| 生成的 EPC region | bundle schema **1**，生成 runtime ABI **1**，whole-operator registry ABI **4**，分别由 manifest、生成符号和运行时内核注册表描述。 |

EPC 查询返回的 `SpineTensorDesc::mem.data` 为空，名称、shape 和 stride 由模型持有。
调用方复制 `mem`，绑定满足对齐和容量要求的独立缓冲区，并保持其有效直至同步 Run 返回。

生成 kernel/runtime ABI 由 [`spacemit_epc_core.h`](../include/spacemit_epc_core.h)、
[内核契约](tile_compiler/spe_kernel.md) 和 [EPC 部署约定](tile_compiler/spine_epc_runtime.md#4-deploying-a-bundle) 维护。
原生 SDK 调用方及部署产物需要与同一发布的 EP、core、编译 kit 或 EPC runtime 匹配。
Python 装载方式及运维参数见[配置参考](configuration_reference.md)与
[EPC Python 说明](tile_compiler/spine_epc_runtime.md#python-inference-spacemit_epc)。

## 运行时基础设施与内核

- `libspacemit_core.so` 统一承载进程级内存服务、SHA-256、profiling、SpeRT 与标准/扩展内核。
  `Alloc`、`Free` 是执行器、生成代码 hook 和 EPC runtime 的共同入口，分配失败通过空指针报告。
  SpeRT 负责硬件目标、worker、barrier 和共享 scratch。
  [core 内存](../src/core/memory.h) · [core 依赖边界](tile_compiler/spine_epc_runtime.md#1-the-core-layer)
- `spine_utils` 提供引擎侧环境解析、路径、ONNX 属性和 NPY 工具。生命周期内存规划器
  `spacemit::storage` 的源码位于 `src/core/spine_memory_planner.*`，由引擎工具库编译并依赖 Abseil。
  [工具库构建](../src/utils/CMakeLists.txt) · [编译 kit](../cmake/spine_ccpkg.cmake)
- 算子 dispatch 和 TileCompiler 根据架构、VLEN、dtype、布局及可用资源选择内核。
  编译 kit 通过 `target.txt` 描述目标机器与 kernel capabilities，并携带 core 与公共头。
  SDK 和编译 kit 均随附 DLPack 头和许可证。
  内核输入输出、stride 单位、对齐和 scratch 以各 kernel 契约为准。
  [内核开发与接口](okf-helper/references/INDEX.md) · [TileCompiler 内核规则](tile_compiler/spe_kernel.md)

算子维护入口为 [Default 算子开发指南](operator_development_guide.md)、
[PIR 算子定义](pir_op_def.md) 和 [ONNX 后端支持表](supported_operators.md)。
