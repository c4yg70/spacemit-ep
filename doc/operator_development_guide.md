# Default 算子开发指南

本文适用于为 Default 新增 ONNX 算子、扩大已有算子的支持范围，以及维护 PIR 专化、
dispatch 和布局。Default 通过 `SPACEMIT_EP_IMPL_BACKEND=default` 选择。
`default_legacy` 已停止维护，现有兼容入口见配置参考。
[架构总览](architecture.md) · [配置参考](configuration_reference.md)

## 标准工作流

| 步骤 | 开发动作 | 完成依据 |
| --- | --- | --- |
| 1. 定义 | 用代表性 ONNX 节点或最小子图确定语义和支持范围。找一个相近实现，沿能力表、导入、PIR、Item 追到实际内核。 | 写清支持的 domain、版本、dtype、shape、布局和常量条件。为新增行为选出一个可区分对错的参考用例。 |
| 2. 实现 | 优先复用已有 PIR、Item 和 kernel。需要新的 Pass 时，落实保留输出、拒绝条件和专化后的消费者。 | 首次编译可以准备所需的常量和 dispatch。每次运行用当前 I/O，支持的形状变化可以 redispatch。 |
| 3. 注册 | 接通 ONNX 准入、导入、IR、dispatch 工厂和内核。沿成功路径检查必需的准备 op、可选分支和物化路径。 | 支持条件在每个阶段都成立。按实际支持更新算子支持表、PIR 定义和受影响的设计文档。 |
| 4. 验证 | 跑相关 GTest 和最小 ONNX 用例。按影响范围验证共享前端、TileCompiler 或目标板 kernel。 | 记录构建版本、命令、用例、后端、线程和结果。需要时确认实际分区和 dispatch。 |

仓库的算子工作流将单文件小改、常规算子开发和涉及多算子、新布局或内核 ABI 的变更分级。
常规路径先侦察、再实现和验证。较大的变更按现有流程先确认布局、资源及 ABI 设计。
验证记录和收尾沿用项目约定。
[算子工作流](../.agents/prompts/operator-dev.md) · [工作记录](../.agents/shared/run.md) ·
[贡献指南](CONTRIBUTING.md)

## 1. 定义

### 定位改动层级

| 需求 | 推荐实现 |
| --- | --- |
| 新 ONNX 名称、版本或等价表达已有语义 | 在能力检查和导入器中解析源契约，复用已有 PIR op 或等价的 op 组合。 |
| PIR 缺少所需语义 | 先定义 operand、result、属性、验证与 shape inference，再接入消费该 op 的后端。 |
| 同一语义需要布局转换、权重打包、融合或目标算法 | 在共享规范化或目标专化阶段表达改写，沿用相应的 PIR op 和准备阶段。 |
| 算法相同，需要覆盖一种新的 dtype、布局或硬件 | 优先扩展现有 dispatch 和 kernel 选择。先核对已有 artifact 的实际注册和适用参数。 |
| 需要视图、原地写或跨 op 复用存储 | 把关系交给布局计划证明，并为无法证明的图保留可执行的物化路径。 |

### 写清源算子契约

| 内容 | 需要确定的条件 |
| --- | --- |
| 源签名 | ONNX domain、schema 版本、输入输出顺序、可选槽位、缺省属性及旧版本的语义差异。 |
| 类型与精度 | 允许的输入、输出和累加 dtype，隐式或显式转换的时机，舍入、饱和以及空域行为。 |
| 形状与布局 | 各个 rank 的语义轴、广播方向、输出 rank、symbolic 维度、零长度维度和物理布局。 |
| 控制输入 | `shape`、`axes`、`sizes` 等值来自属性、不可变 initializer，还是本次调用。明确可接受的来源、rank、dtype 和元素数。 |
| 量化 | 存储类型、per-tensor 或 per-axis、归一化后的 axis、scale/zero point 的 dtype、长度、常量性和默认值，以及累加和输出编码。 |

例如，`Sub` 按尾维广播计算 `lhs - rhs`。对 FP32 标量 `2` 和向量 `[1, -1, 4]`，
结果是 `[1, 3, -2]`。这个用例可以区分左侧标量广播和错误的操作数交换。
Default 的 `Sub` 源节点校验拒绝携带旧 `axis`、`broadcast` 属性或版本低于 7 的节点。
对 `PRelu` 则需要验证 slope 可广播到输入形状并且结果保持输入形状。
[二元源约束](../src/backend/default/spine_default_capability.cc) ·
[二元数值用例](../test/backend/default/operator/pointwise/binary_test.cc)

对于依赖运行时数据值的输出形状，要先核对现有执行入口能否支持。Default 在 `Compile` 后向
ORT 提供输出 shape，随后才绑定输出数据。输入签名使用可选槽的在场状态、dtype、rank 和 shape。
相同签名的新数据会复用既有编译状态。因此，由数据值决定形状的控制输入需要显式的编译或运行契约。
[执行回调](../src/frontend/onnxruntime/spacemit_ep.cc) ·
[输入签名](../src/framework/spine_graph_executor.cc)

### 对齐共享准入、后端校验和导入

1. `GetCapability` 先用 `OrtGraphImporter` 导入候选图，再按全局白名单 `SpineOpManager` 的
   域、类型、属性和 dtype 约束参与分区。标准 ONNX、`com.microsoft` 和 ORT 内部 NHWC 域
   以 op type 查表，其他域用 `domain.op_type`。用现有的 capability helper 表达全局候选条件，
   候选并集独立于所选后端。
2. ORT `Compile` 重新导入 fused graph，由 `CheckAndLegalizeGraph` 调用所选后端的 capability
   逐节点校验实际分区。
   此处可检查图中的 initializer 等上下文。已经分给 EP 的节点在这里失败，会报告编译错误。
   支持表中 Default 和 TileCompiler 各自的条件以各后端实际闭合的路径为准。
3. `SpineGraphImporter` 将源节点归一化为 PIR。ONNX 名称、opset 差异、缺省属性、
   负轴、可选输入和控制常量在这一层转换。空间算子按 domain、语义 rank 和布局属性确定轴，
   已由 ORT 转为 channel-last 的节点按转换后的布局解释。激活的轴变换和权重的布局分别处理。

写导入规则时保留端口身份和结果顺序。可覆盖 initializer 是运行时输入，缺省时才用 initializer 的值。
要求不可变参数的规则应核对这一属性，再读取具体内容。rank 0 表示逻辑标量，零长度维表示空张量。
未知秩、符号维和缺省槽位也应分别保留。对缺省输入的语义依赖已登记的 schema。
[ORT 图导入](../src/frontend/onnxruntime/ort_graph_importer.cc) ·
[共享能力表](../src/frontend/spacemit_op_manager.cc) ·
[Default 校验](../src/backend/default/spine_default_capability.cc) ·
[PIR 导入](../src/paddle/frontend/spine_graph_importer.cc)

### 定义和注册 PIR schema

优先查 PIR 算子定义和现有消费者。为同一语义新增 ONNX 入口时，通常只需补充导入规则。
只有新增或变更 PIR 契约时才调整 schema。每个契约应定义固定槽位、可选值、结果顺序、
属性类型及缺省值，并提供可由共享 shape pass 调用的形状推导。已知 rank 的符号维应能传播，
具体维度在输入绑定后重新推导。存在已知冲突时尽早用相应验证接口报告。

- 通用 op 从 `ops.yaml` 定义生成。修改 YAML 后从仓库根目录运行下面的生成命令，检查
  `pd_op.h` 和 `pd_op_type_ids.cc` 的实际 diff，并检查同一脚本生成的 CINN 文件。
  `RegisterOperatorDialect` 使用生成的 `SPACEMIT_PD_OP_LIST` 登记通用 op。
- 需要自定义 region、特殊验证或算法推导的 op 按已有的 `spine_op.h/.cc` 或同类手写 op 实现，
  在 `RegisterOperatorDialect` 登记类型。核对 `Build`、签名验证、类型 ID 和具体及符号形状推导，
  需要参与布局传播的 op 也要核对 axis role 接口。

```bash
python3 src/paddle/fluid_meta/pir/dialect/operator/ir/gen_generic_op.py
```

生成器使用 PyYAML。示例 `Sub` 对应 `pd_op.subtract`，两个数据输入排在前面，
带编码的 schema 保留各自的 scale/zero point 槽位。浮点路径只有两个有效数据输入。
`OperatorItem::OpType()` 始终返回完整的 `pd_op.*` 名称。诊断和 profile 通过
`pir::SourceOf(op)` 获取源节点的名称、domain 和版本。没有来源时分别使用 PIR 名称、空域和 0。
来源通过 PIR 结果的 property 传播，不参与语义匹配和工厂选择。
[PIR 算子定义](pir_op_def.md) ·
[通用 schema](../src/paddle/fluid_meta/pir/dialect/operator/ir/ops.yaml) ·
[生成器](../src/paddle/fluid_meta/pir/dialect/operator/ir/gen_generic_op.py) ·
[手写 op](../src/paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h) ·
[方言注册](../src/paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.cc)

### 选择规范化与专化阶段

- 共享前端处理与后端算法无关的布局、属性、常量折叠以及等价融合。改写以真实的 SSA
  连接、类型、形状约束和 graph output 为依据。替换或删减 op 前核对所有 reader，包括
  图输出绑定及常量表之类的 IR 外引用。
- 目标专化结合 target、dtype、可证明的几何和 kernel 支持，选择算法 op、分块及 epilogue。
  需要准备权重或编码时，显式生成准备 op，并检查该 op 的 Init 和 Forward 消费闭环。
  静态几何不足时保留可执行的语义路径，或在对应后端能力边界收窄支持。
- Default 的 QDQ 和原地 ConvAdd 通过已有 consumer 条件启用。扩展它们时先核对带编码的结果
  是否有实际消费者。改动共享 op 或 Pass 时检查 TileCompiler 的匹配、形状和 lowering。
  同时保留匹配与拒绝的图用例，确认其他 reader、外部输出和原有浮点路径仍符合契约。

[共享规范化](tile_compiler/frontend_canonicalization.md) ·
[Default 前端入口](../src/paddle/frontend/frontend_optimize.cc) ·
[目标专化](../src/paddle/frontend/passes_target_specialization.cc)

## 2. 实现

### Item、dispatch 与 kernel 的职责

结构改写完成后，执行器调用 `OperatorManager::CreateOperator(const pir::Operation &)`，
按 PIR 名称查找 `OperatorSpec`。每个 `OperatorItem` 持有一份注册规格，借用所在 Program 中的 op。
Program 和源图需要覆盖 Item 的整个生命周期。创建 Item 后可以更新绑定和张量元数据，
不能再做会替换所借用 op 的结构改写。

Item 读取 PIR 属性、描述各个输入输出槽位、检查布局与常量存储。首次初始化时调用
`spec.create`，工厂按当前类型和编码选择 dispatch。`DispatchInputs` 借用的规格数组和
选项只在这次调用期间有效。后续 `KernelReDispatch` 复用已选 dispatch，更新调度几何。
kernel 按自身 ABI 计算给定的区间或 tile。
[OperatorItem](../src/backend/default/operator_item.h) ·
[ComputeDispatch](../src/backend/default/impl/operator_dispatch.h)

| 阶段 | 实现约束 |
| --- | --- |
| `CompileProgram` | 导入、规范化和专化 PIR，处理输出物化并建立静态布局关系。 |
| `ReCompile` | 输入签名变化时重新推导具体 shape 和布局，建立或刷新 SSA 缓冲描述及输出端口元数据。 |
| `KernelDispatch` | 首次按 op、dtype、arch/VLEN 等条件装配 Item 和 kernel，按依赖顺序运行常量准备。 |
| `KernelReDispatch` | 用具体 shape、每个张量的布局、worker 数及 scratch 容量，更新运行内存、工作区和任务划分。校验初始化时确定的内核合同依然成立。 |
| `Predict` / `Run` | 执行器绑定本次数据并发起 SpeRT 运行。dispatch 按传入的 worker ID 执行计划内的区间，读取当前描述符中的数据地址。 |

端到端测试从 ONNX 语义的 SpineGraph 导入。直接测试调度时，先声明 `PirItems`，
再用 `Wire` 从测试持有的 `DLTensor` 和 PIR 属性创建 Item。夹具拥有 Program，
同一个描述符连接生产者和消费者，测试可单独控制 pitch、地址、工作区和 worker。
可选空槽传入 `nullptr`，常量索引保留原始槽号，使用 `HasInput` 判断槽位是否存在。
[执行器实现](../src/backend/default/spine_default_graph_executor.cc) ·
[PIR 测试夹具](../test/backend/default/operator/pir_item_fixture.h) ·
[工厂选择用例](../test/backend/default/runtime/operator_manager_test.cc)

### 张量描述符、布局和别名

- **元数据与地址。** 每个 PIR SSA value 对应一个由执行器持有的稳定 `DLTensor` 对象。
  Item 借用指针列表，redispatch 根据当次描述构建几何快照，`Run` 用 `view.data` 取得当前地址。
  调用会更新输入和输出地址，shape 变化时还会刷新 shape/stride 数组。`Run` 写入计划的
  输出数据区，描述符和绑定列表由执行器管理。
- **计量单位。** `DLTensor::strides` 和 `SpineTensorInfo::element_strides` 按元素计。
  空 stride 表示紧凑行主序。用 `detail::Layout` 根据 dtype 宽度生成字节布局，
  在 kernel 调用点按其 ABI 确定 stride 和 offset 单位。每个操作数和结果都使用自己的布局。
- **物理跨度。** 图端口使用紧凑 CPU 布局和零 `byte_offset`。内部 channels-last 视图末轴连续，
  外层 pitch 为正且按元素宽度对齐，需覆盖内层物理跨度。长度为一的轴按内层跨度规范化。
  以 FP32 的 `shape=[2,3]` 和
  `strides=[5,1]` 为例，逻辑大小为 24 字节，行首相隔 20 字节，访问跨度为 32 字节。
  分配和容量校验用物理跨度，计算和写回限定在逻辑元素，保留行尾空隙和 sibling slice。
- **范围检查。** 计算元素数、字节跨度、对齐、tile 数和 workspace 偏移时复用已检查的算术。
  解析符号维之后再计算物理大小。空张量先判断输出域和算子语义，再决定是否读输入。
  例如空的计算区间可直接结束，带 padding 的算子仍可能需要产生非空输出。
- **存储证明。** `TensorLayoutPlan` 管理显式 view、Split/Concat slice 和允许的原地映射。
  检查物理映射、旧值的最后读者和调用方输出。只在证明成立时共享 owner，否则走物化。
  直接执行 Item 的测试应覆盖相应的 alias 约束。整图路径的绑定证明由执行器设置。

[公共 DLPack 定义](../include/spacemit_ep_core.h) ·
[字节布局转换](../src/backend/default/impl/native_kernel_utils.h) ·
[Default 布局计划](architecture.md#default-执行与内存规划) ·
[带 pitch 的执行器用例](../test/backend/default/runtime/default_tensor_layout_test.cc)

### 常量准备和每次调用的临时存储

不可变 initializer 及其准备结果由执行器持有。当前端将依赖纯常量的准备链收进
`pd_op.module_init` 后，准备 Item 按依赖顺序执行一次，常量结果由持久内存计划分配。
准备使用单 worker、scalar/RVV 和外部工作区，`spert::Context` 可以为空。
运行 dispatch 借用已准备好的缓冲区。随输入变化的权重、bias 或编码，按其 schema 在每次运行时读取。

构造静态张量常量时使用 `pd_op.assign_value`。`values` 可为一个广播值，也可按逻辑顺序
给出完整列表。构造 INT64 常量时直接传整数。可在编译期确定的 view 参数折入属性，
实际参与计算或绑定到图输出的常量由 `module_init` 物化。

Conv/MatMul 的 pack operand 应匹配专化 op 约定的 shape、dtype 和块布局。
已有预处理能够产生所需格式时优先复用它，通过 SSA 结果传给计算 op。
添加可移入 Init 的规则应证明其依赖闭合，并同时核对 Init 的可用 kernel 和生命周期。
运行 shape 更新时沿用已经准备的不可变数据。
[常量准备实现](../src/backend/default/spine_default_graph_executor.cc) ·
[共享前端准备契约](tile_compiler/frontend_canonicalization.md#preparation-and-runtime-consumers)

对于每次运行的临时缓冲，推荐在 redispatch 计算容量和对齐，通过 `WorkspaceBytes()`
报告外部工作区需求。按 worker 划分写区域，按 `context` 提供的实际容量和对齐使用 TCM，
并在需要时使用已规划的外部切片。调度选择与实际绑定采用同一份容量计算，包含足够的尾部读写范围。
执行器在运行前分配中间张量，并按所有运行 Item 的最大需求保留一块对齐工作区。
`Run` 从执行器借用这块空间，按本次地址构造 kernel 参数。Item 的所有 worker 返回后，
该空间才能用于下一项。常量准备只在单次执行期间持有工作区。

worker 应按互斥的逻辑输出范围工作。完整归约域、输出尾块和无任务 worker 也要考虑。
同一个 Item 内若用 barrier 交接数据，所有参与的 worker 按同一阶段到达 barrier。
图执行器还在相邻 Item 之间同步。单 worker 的常量准备路径使用可独立运行的计算逻辑。
[执行器工作区](../src/backend/default/spine_default_graph_executor.cc) ·
[共享工作区测试](../test/backend/default/runtime/shared_workspace_test.cc)

### 量化与数值契约

先核对浮点语义及实际的编码槽位，再扩展量化路径。各操作数和结果保留自己的 scale、
zero point 和存储 dtype。对于 per-axis 编码，布局改写后要验证 axis 和参数长度仍对应
同一逻辑维度。融合前端要分别核对带输出 Q 的编码结果和只有输入 DQ 的浮点结果，按已有
后端支持条件选择计算形式。

dispatch 的数值行为随算法 op 的契约确定。检查累加 dtype、bias 或 epilogue 的顺序、
舍入和饱和发生的边界。覆盖非零、互不相同的 zero point，以及会触发饱和或窄化的值。
[QDQ 前端契约](tile_compiler/frontend_canonicalization.md) ·
[编码和 kernel 约束](okf-helper/references/pointwise_2d.md) ·
[二元量化用例](../test/backend/default/operator/pointwise/binary_test.cc)

### 选择 kernel 和组织实现

1. 在 OKF 中核对具体 dtype、arch/VLEN、地址对齐、连续性、alias、tail、scratch 和 stride。
   根据实际 artifact 注册选择函数。照 kernel 契约验证 stride 可表达的访问模式。
   例如几个 2D pointwise 扩展内核的 offset 和 pitch 都按字节传入。
2. 在 dispatch 初始化时选择可用实现，redispatch 更新广播、tile、线程及工作区等数据。
   优先复用现有 scalar/RVV/IME 组合和合法 fallback。若缺少完整实现，在准入层收窄支持，
   或按扩展内核流程补齐实际需要的组合。
3. 一般工厂直接在 `operator_manager.cc` 中复用适配函数。需要按编码或类型选择不同实现、
   校验字面量等额外逻辑时，在同族 `spine_*.cc` 中定义具名工厂。调度和计算实现放在
   `impl/`。沿用 `Create*Dispatch` 和同族已有的 dispatch 类型命名。`Name()` 用已有的
   小写下划线风格描述执行路线，如 `binary` 或 `binary_int8`，便于验证。
4. 在能力检查、创建或 redispatch 阶段校验固定属性、槽位、dtype 及范围。
   运行时校验本次绑定或实际 launch 的错误。复用 `SPINE_EXPECT` 和
   `SPINE_THROW_INVALID_ARGUMENT` 等约定，保留错误类别，用格式化参数传递节点名和实际值。

[OKF 索引](okf-helper/references/INDEX.md) ·
[2D pointwise 约定](okf-helper/references/pointwise_2d.md) ·
[扩展内核开发流程](../.agents/skills/kernel-ext-dev/SKILL.md) ·
[异常接口](../src/core/spine_exception.h)

浮点 `Sub` 的实现可以沿 `pd_op.subtract` → `SelectBinaryDispatch` → `CreateBinaryDispatch`
→ `SpineBinaryDispatch` 阅读。dispatch 选择 `SUB` 的 2D kernel。广播调度保留两个输入的逻辑轴
与相对位置，并在同一合法矩形内合并计算。带量化编码的图经过前端规则后走相应的 INT8 路径。
[Binary 工厂](../src/backend/default/spine_binary.cc) ·
[Binary dispatch](../src/backend/default/impl/spine_compute_binary_impl.cc) ·
[广播调度](../src/backend/default/impl/spine_binary_broadcast_schedule.h)

## 3. 注册

| 接口 | 检查项 |
| --- | --- |
| ONNX 共享准入 | `SpineOpManager` 的 key 与源 domain/op type 匹配。 |
| Default 准入与导入 | `CheckAndLegalizeDefaultGraph` 允许的源合同都可导入，其结果在 PIR 中可推导并消费。 |
| PIR 方言 | 通用 op 通过生成列表登记，手写 op 在 `RegisterOperatorDialect` 登记。 |
| Default 注册 | 在 `OperatorManager` 的注册表中以完整 `pd_op.*` 名称登记 `OperatorSpec`，覆盖准备和物化 op。跨文件使用的具名选择工厂在 `operator_def.h` 声明。 |
| Dispatch | 在 `impl/operator_dispatch.h` 集中声明 `Create*Dispatch`，实现在同族 `impl/*.cc`。 |
| 编译与链接 | `spine_operator_impl` 收集 Default 的 `*.cc` 和 `impl/*.cc`。能力校验由独立 target 编译。扩展 kernel 的注册与架构构建条件也要匹配。测试源文件在测试 CMake 显式添加。 |

按工厂契约选择注册方式。

- `SingleOutput<CreateGatherDispatch>` 等适配函数要求一个结果且第 0 个输入存在，
  再调用接收单个输出规格或不需要参数的工厂。归一化的单输出工厂用 `Normalization`，
  让对应 dispatch 校验输入槽位。
- `MultipleOutputs<CreateSplitDispatch>` 将完整的输出规格数组交给工厂。
  `DynamicQuantizeLinear` 的量化值、scale 和 zero point 也走这条路径。
- `pd_op.assign_value` 用专用工厂从 PIR 解码字面量，校验零输入、元素数量和宽度。
  `pd_op.clip` 优先识别编码槽位，再区分整数及 FP64 Clip 和普通浮点路径。
- 要求通道在末轴的空间算子显式指定 `LayoutRule::kChannelsLast`，例如
  `{ &SingleOutput<CreateResizeDispatch>, LayoutRule::kChannelsLast }`。其余使用默认布局规则。
  `Register` 拒绝缺少 `pd_op.` 前缀、空后缀和空工厂，重复注册返回 `false` 并保留原有规格。

[注册规格](../src/backend/default/operator_manager.h) ·
[具名工厂](../src/backend/default/operator_def.h) ·
[Default 注册表](../src/backend/default/operator_manager.cc) ·
[Default 构建](../src/backend/default/CMakeLists.txt) ·
[测试构建](../test/backend/default/CMakeLists.txt)

按可验证的范围更新 ONNX 支持表，写清独立算子与依赖特定子图融合的条件。PIR schema 变化更新
PIR 算子定义。共享前端、内核 ABI 或编译策略变化同时更新对应设计或 OKF 条目。
[PIR 定义](pir_op_def.md) · [ONNX 后端支持表](supported_operators.md) ·
[TileCompiler 文档](tile_compiler/README.md) · [OKF 索引](okf-helper/references/INDEX.md)

## 4. 验证

### 按风险选择测试入口

| 要证明的行为 | 推荐用例 |
| --- | --- |
| 数值语义与类型 | 在 `test/backend/default/operator/<family>/` 从 ONNX 语义构造图，经 Default 执行器比较独立参考。检查结果 dtype、shape 和内容。 |
| 准入和拒绝条件 | 用 `capability/` 验证 domain、opset、属性、dtype、shape 及静态控制输入。涉及 ORT 准入时，用最小 ONNX 用例确认实际分区。 |
| 运行状态复用 | 用 `RunGraphSequence` 在同一执行器上换地址、内容或形状。覆盖同签名重绑，以及受支持的形状 A → B → A。断言每次的输出值和元数据。 |
| 内存布局与工作区 | 在 `runtime/` 按风险验证独立的输入/输出 pitch、padding、尾块、视图存活期或 worker scratch。用哨兵或实际 reader 检查未写区域。 |
| 共享前端或 TileCompiler | 在 TileCompiler 的 `optimizer/` 从源图验证共享 Pass 的形状、匹配条件和产物，需要时选对应的 lowering 或模型用例。 |
| 内核实现 | 选择对应的 scalar 或目标 ISA 测试，用 dtype、尾部、对齐和工作区相关组合覆盖本次内核变化。 |

[测试目录与目标](testing/README.md) ·
[Default 测试工具](../test/backend/default/operator/operator_test_utils.h) ·
[共享 Pass 用例](../test/backend/tile_compiler/optimizer/)

Default 数值测试优先用 `GraphBuilder`、`MakeTensor` 和 `RunGraph`。
该 helper 从工厂创建后端，按运行入口绑定 I/O，并检查调用方输出边界。
当选择具体 dispatch 是待验证行为时，传入 `expected_dispatch`。
下面以 `spacemit::test` 中的用法演示前述左标量 `Sub`。

```cpp
const auto dtype = core::dtype::kFloat32;
GraphBuilder graph("sub_scalar_broadcast");
graph.AddInput("lhs", {}, dtype);
graph.AddInput("rhs", {3}, dtype);
graph.AddOutput("out", {3}, dtype);
graph.AddNode("sub", "Sub", {"lhs", "rhs"}, {"out"}).SetSinceVersion(13);

const TensorMap inputs{
    {"lhs", MakeTensor(dtype, {}, {2})},
    {"rhs", MakeTensor(dtype, {3}, {1, -1, 4})},
};
const auto outputs = RunGraph(graph.Build(), inputs, {}, 2, "binary");
ExpectTensorNear(outputs.at("out"), dtype, {3}, {1, 3, -2}, 0.0);
```

参考值应独立于产线调度。优先用能暴露错误的输入，例如 Sub/Div 的左右非交换值、
归约的最后一个 tie、量化的非零 zero point 与饱和、内部 view 的独立行距。
按本次风险选能够失败的已有用例，只有现有用例缺少必要证据时才扩展覆盖。
[PRelu 与广播用例](../test/backend/default/operator/pointwise/binary_test.cc) ·
[动态 MatMul 用例](../test/backend/default/operator/matmul/matmul_test.cc)

### 定向构建和执行

在启用了 `SPACEMIT_EP_BUILD_TESTS` 的构建目录中，先用 `--gtest_list_tests`
确认筛选名，再运行受影响的 case。下面选现有的 Sub 左标量用例，`BUILD_DIR` 指向当前构建树。

```bash
cmake --build "$BUILD_DIR" --target spacemit_ep_test_backend_default
default_test="$BUILD_DIR/test/backend/default/spacemit_ep_test_backend_default"
"$default_test" --gtest_filter='*OperatorBinary.*/Sub_LeftScalar_*' --gtest_list_tests
"$default_test" --gtest_filter='*OperatorBinary.*/Sub_LeftScalar_*'
```

新增 ONNX 支持时，用本次构建的 `onnx_test_runner` 和 EP 验证含独立参考输出的模型 case。
选择 Default 并记录本次 worker 数。全 EP 的最小用例可关闭 CPU fallback，便于确认被测节点
实际进入 EP。最小用例也需要满足分区分数，必要时用能稳定入区的小图。允许混合执行的模型则
核对 EP 分区或子图 dump。下面示例使用全 EP 用例，
变量指向本次部署的 runner、EP 库、用例目录和具体名称。

```bash
"$ONNX_TEST_RUNNER" "$MODEL_DATA_DIR" -n "$CASE_NAME" \
    -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
    -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|1" \
    -C "session.disable_cpu_ep_fallback|1 session.qdqisint8allowed|1"
```

按改动范围做 riscv64 交叉构建及 K1、K3 定向验证。板端使用本次构建和部署的产物，
确认设备负载满足项目验证要求。模型的精度结果记录 case、参考输出、容差和实际后端。
先看具体失败位置和分区，可通过子图 dump、profile 以及测试 helper 的 dispatch 名定位路径。
[构建和板端验证](../.agents/skills/build-verify/SKILL.md) ·
[ONNX runner 参数](tools/onnx_test_runner/README.md) ·
[调试参数](configuration_reference.md#调试与-profile)

### 常见失败从哪里查

| 观察 | 优先检查 |
| --- | --- |
| ORT 未分给 EP | 候选图导入诊断、共享能力表、节点过滤、分区分数，以及 ORT 是否已改写域或布局。 |
| ORT Compile 报后端不支持 | 实际 fused graph、Default 校验及其控制输入的可用性。 |
| 首次运行时编译报 Item 或 kernel 缺失 | 看专化后 PIR 的准确名称、准备 op、`OperatorManager` 注册及当前构建的 artifact。 |
| 只在第二帧或换 shape 后失败 | 检查是否缓存了旧数据地址、shape、pitch、输出容量或 workspace。验证 ReCompile 与 redispatch 的更新路径。 |
| 多 worker 或带 pitch 才失败 | 检查逻辑坐标到字节地址的映射、输出划分、尾部读写、scratch 对齐和所有 worker 的同步顺序。 |

按项目规则提交验证通过的改动。交付时列出支持范围、主要注册点、运行过的命令和仍待验证的组合。
[贡献指南](CONTRIBUTING.md) · [工作流收尾](../.agents/prompts/operator-dev.md)
