# Default 算子开发指南

本文适用于为 Default 新增 ONNX 算子、扩大已有算子的支持范围，以及维护 PIR 专化、
dispatch 和布局。Default 通过 `SPACEMIT_EP_IMPL_BACKEND=default` 选择。
[架构总览](architecture.md) · [配置参考](configuration_reference.md)

## 标准工作流

| 步骤 | 开发动作 | 完成依据 |
| --- | --- | --- |
| 1. 定义 | 用代表性 ONNX 节点或最小子图确定语义和支持范围。找一个相近实现，沿能力表、导入、PIR、Item 追到实际内核。 | 写清支持的 domain、版本、dtype、shape、布局和常量条件。为新增行为选出一个可区分对错的参考用例。 |
| 2. 实现 | 优先复用已有 PIR、Item 和 kernel。需要新的 Pass 时，落实保留输出、拒绝条件和专化后的消费者。 | 分区编译时准备全部常量和静态 dispatch。每次运行用当前 I/O，支持的形状变化可以 redispatch。 |
| 3. 注册 | 接通 ONNX 准入、导入、IR、dispatch 工厂和内核。沿成功路径检查必需的准备 op、可选分支和物化路径。 | 支持条件在每个阶段都成立。按实际支持更新算子支持表、PIR 定义和受影响的设计文档。 |
| 4. 验证 | 跑相关 GTest 和最小 ONNX 用例。按影响范围验证共享前端、TileCompiler 或目标板 kernel。 | 记录构建版本、命令、用例、后端、线程和结果。需要时确认实际分区和 dispatch。 |

Agent 按交付目标选择[新增能力](../.agents/prompts/feature.md)、[修复缺陷](../.agents/prompts/bug-fix.md)
或[性能优化](../.agents/prompts/performance.md)，复用 [Default 开发技能](../.agents/skills/default-operator-dev/SKILL.md)。
依据实际契约和影响范围[判断风险](../.agents/shared/risk.md)，按[验证证据](../.agents/shared/evidence.md)
与[工作记录](../.agents/shared/run.md)约定交付。分支及提交要求见[贡献指南](CONTRIBUTING.md)。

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

对于依赖运行时数据值的输出形状，要先核对现有执行入口能否支持。Default 在 `PrepareForRun` 后向
ORT 提供输出 shape，随后才绑定输出数据。输入签名使用可选槽的在场状态、dtype、rank 和 shape。
Default 还将影响动态 `Reshape` 目标的运行时整数输入值计入签名，未命中时用同一份快照推导形状。
新增依赖数据值的形状控制输入时，需同步更新签名和绑定逻辑。
[执行回调](../src/frontend/onnxruntime/spacemit_ep.cc) ·
[输入签名](../src/framework/spine_graph_executor.cc)

### 对齐前端准入、后端校验和导入

1. `GetCapability` 先用 `OrtGraphImporter` 导入候选图，由 `SpineOpManager` 直接复用
   Default 能力判定（`IsDefaultNodeSupported`，独立于当前所选后端）过滤节点，并叠加配置禁用列表与节点评分。
   多分区场景下，EP 还会对每个分区的诱导子图迭代验证自洽性，将因分区切分破坏邻居依赖的节点退回 CPU EP 并重新分区。
2. ORT `Compile` 重新导入 fused graph，由 `CheckAndLegalizeGraph` 调用所选后端的 capability
   逐节点校验实际分区。Default 复用同一份能力判定；其他后端（如 `tile_compiler`）在此阶段校验各自的收窄约束，
   未通过时报告携带后端、节点名和算子类型的编译错误。
   支持表中 Default 和 TileCompiler 各自的条件以各后端实际闭合的路径为准。
3. `SpineGraphImporter` 通过 `ImportOpRule` 映射表分 6 个阶段将源节点归一化为 PIR（目标 `pd_op`
   解析、属性归一化、`OperandPolicy` 操作数收集、量化前准备或直接展开、量化槽位补齐与
   `ResultTypePolicy` 结果类型构造、后置规范化与默认发射），`LookupPdOp` 直接读取同一张表。
   ONNX 名称、opset 差异、缺省属性、负轴、可选输入和控制常量在这一层转换；新增或调整导入行为时
   只需在 `MakeImportOpRules()` 注册对应规则钩子，并用
   `spacemit_ep_test_optimizer --gtest_filter='SpineGraphImporterDispatch.*'` 验证派发契约。
   空间算子按 domain、语义 rank 和布局属性确定轴，已由 ORT 转为 channel-last 的节点按转换后的布局解释。
   激活的轴变换和权重的布局分别处理。

准入和 PIR 导入共用的 ONNX 算子校验与参数解析，统一在 [op_utils.h](../src/paddle/frontend/op_utils.h)
声明，在 [op_utils.cc](../src/paddle/frontend/op_utils.cc) 实现。优先复用已有的 Resolve 函数，
让准入和导入对同一份属性、形状及控制输入作出一致判断。后端特有的支持范围仍由对应 capability 决定。

写导入规则时保留端口身份和结果顺序。可覆盖 initializer 是运行时输入，缺省时才用 initializer 的值。
要求不可变参数的规则应核对这一属性，再读取具体内容。rank 0 表示逻辑标量，零长度维表示空张量。
未知秩、符号维和缺省槽位也应分别保留。对缺省输入的语义依赖已登记的 schema。
扩展高秩输入时，分别核对 [PIR 形状表示上限](supported_operators.md#default-rank)、算子准入和实际 kernel 的布局要求。
测试应使末轴参与结果，且验证超过上限的输入在预期层被拒绝。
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
  生成器按完整算子名排序 [PdOpSchema 构图描述表](pir_op_def.md#通用算子)，保留 YAML 的参数顺序和算子注册顺序。
  新增或修改参数时，检查常规输入数、属性类型和物化标志。重复的算子名会使生成失败。
- 在[推断规则表](../src/paddle/fluid_meta/pir/dialect/operator/interface/infer_rule.cc)中核对同名规则，
  一起指定静态推断、符号推断和 [Build 策略](pir_op_def.md#导入和构造的实际表示)。
  `kPointwiseOps` 中的 `kUnary` 已批量登记。其余算子可复用已有分组，缺少的推断函数显式填 `nullptr`。
  运行 `spacemit_ep_test_optimizer --gtest_filter='OptimizerOpSchema.*:OptimizerInferRule.*:OptimizerSymbolicShape.*'`
  检查登记完整性和推断行为。新增规则还要覆盖构图后的结果类型和形状推断后的结果。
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
- Default 的 QDQ 和 ConvAdd 融合通过已有 consumer 条件启用。扩展它们时先核对带编码的结果
  是否有实际消费者。改动共享 op 或 Pass 时检查 TileCompiler 的匹配、形状和 lowering。
  同时保留匹配与拒绝的图用例，确认其他 reader、外部输出和原有浮点路径仍符合契约。

[共享规范化](tile_compiler/frontend_canonicalization.md) ·
[Default 前端入口](../src/paddle/frontend/frontend_optimize.cc) ·
[目标专化](../src/paddle/frontend/passes_target_specialization.cc)

## 2. 实现

### Item、dispatch 与 kernel 的职责

结构改写结束后，`OperatorManager::CreateOperator` 按完整的 `pd_op.*` 名称查找 `OperatorSpec`。
每个 Item 持有一份注册规格，借用 Program 中的 op 和执行器拥有的输入输出描述符。
Program 和源图的生命周期必须覆盖 Item。创建 Item 后可更新描述符内容和允许变动的 PIR 属性，
保持 operation 身份、端口顺序和描述符地址稳定。

| 需要做的判断 | 责任位置 | 实现示例 |
| --- | --- | --- |
| 这种输入组合首次是否合法 | 注册适配器、具名工厂或 `Create*Dispatch` | `SameTypeOutput` 比较第 0 个输入与结果。Where 单独要求 BOOL 条件和同型的两个数据输入及结果。 |
| 同一 Item 能否继续沿用已选实现 | `OperatorItem::ConfigureDispatch` 和 `Contract` | 检查有效 arch、VLEN、输入输出数量、完整 dtype、各输入在场状态和常量标记。常量还要保持紧凑布局、shape 和基址。 |
| 选哪个 kernel，哪些属性固定 | dispatch 工厂和构造函数 | 保存核函数或候选集合、轴语义、分块格式和允许固化的常量。只在此次调用中借用 `DispatchInputs` 的数组与选项。 |
| 当前形状怎样执行 | `ComputeDispatch::ReDispatch` | 验证几何关系，更新各自的字节布局、分段、padding、尾块、worker 分工及临时区大小。 |
| 这一帧从哪里读写 | `ComputeDispatch::Run` 和 kernel | 从当前描述符取地址，读取动态参数，按实际资源绑定 scratch，调用核处理分配给当前 worker 的范围。 |

**首次合法性与后续一致性分开检查。** Item 只在第一次绑定成功后保存约束。
dtype 比较包含 `code`、`bits`、`lanes`，INT32 换成等宽 FP32 也会被拒绝。
具体实现可以用 arch、VLEN 和 dtype 选择算法或计算布局。它们的不变性由 Item 统一校验。
rank 是否可变取决于算子语义。worker 数和共享内存预算属于调度参数，变化后需要重新绑定。
保留可选空槽的 `nullptr` 和原始常量槽号，用 `HasInput(i)` 判断是否有值。

[注册规格](../src/backend/default/operator_manager.h) ·
[绑定约束](../src/backend/default/operator_item.cc) ·
[ComputeDispatch 接口](../src/backend/default/impl/operator_dispatch.h)

### 调用顺序与失败处理

| 场景 | 实际调用顺序 | 实现时要保证的行为 |
| --- | --- | --- |
| 首次绑定 | `KernelDispatch → spec.create → ReDispatch` | 构造函数只选核。第一次几何计算与以后重绑共用同一实现。 |
| 增加缓存槽 | `SelectForNewPlan → spec.create`，目标推形后 `KernelReDispatch → ReDispatch` | 工厂看到首次绑定的规格。选完核的对象尚未就绪，不可执行或换出。只为目标几何调度一次。 |
| 容量为 1 时换形状，或淘汰旧槽 | `KernelReDispatch → ReDispatch` | 对象可能来自任意旧签名。重新计算所有依赖几何的字段，尤其注意从空域返回非空域。 |
| 历史命中或沿用活动计划 | 复用已绑定的对象，随后 `Predict → Run` | 不会调用 `ReDispatch`。每帧变化的地址和值必须留给 `Run`。 |

首次绑定失败时，Item 不发布本次选择和约束。重绑失败时，旧几何也不再可执行，
再次成功绑定前 `Predict` 会拒绝调用。动态推形或派发出错后只清空当前副本的可变状态，下次从只读前向模板恢复。
若测试直接调用底层 `Create*Dispatch`，调用者负责满足固定契约，并在查询 `WorkspaceBytes()`
或调用 `Run` 前显式执行一次 `ReDispatch`。经 Item 的测试只需调用一次 `KernelDispatch`。

新增随 `kBound` 推形写回的 PIR 属性时，核对
[`IndexShapeState`、`SaveShape` 和 `RestoreShape`](../src/backend/default/spine_default_graph_executor.cc)。
新增按输入内容决定形状的控制量时，还要把值纳入签名，并将同一快照交给推形。
若改变内存 owner 的顺序或生命周期，同步核对 `RuntimeMemoryPlan::Build` 和 `Apply`。
完整的命中、淘汰和地址重建过程见[动态形状缓存](architecture.md#动态形状缓存)。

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
[带 pitch 的执行器用例](../test/backend/default/runtime/pitched_layout_contract_test.cc)

### 常量准备和每次调用的临时存储

通过 `TensorDataContext::Find` 读取不可变 initializer。准备 Item 只能在执行期间读取其输入，
不能缓存编译期借用指针。前端把纯常量准备链收进 `pd_op.module_init` 后，Default 按依赖顺序
为分区执行一次准备。只为取得所有权的 Copy 可以直接复用布局相同、对齐且只读的独立折叠块。
其他持久结果写入已规划的切片，前向模板和副本共享这些切片的所有者。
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

### 固定选核与几何更新

给 dispatch 增加字段前，先判断它的有效期。

- 只随算子属性、目标和固定端口类型变化的字段在创建时保存。只有身份和存储都稳定的常量才能提前读取。
- 随具体 shape 或资源预算变化的寻址、分工和临时区需求由重绑刷新。
- 同一签名下仍可能改变的运行数据，例如 Clip 边界、动态编码和索引，由 `Run` 读取。影响输出形状的控制值还要纳入签名。

| 算子 | 创建时固定 | 随几何或调用变化 |
| --- | --- | --- |
| [Softmax / LogSoftmax](../src/backend/default/impl/spine_compute_softmax_impl.cc) | 按归约轴选扩展核。非末轴用 NC，末轴用 CN。 | 重算 N、可合并的 C、输入输出独立 pitch 和工作区。pitch 不改变所选方向。 |
| [Reduce](../src/backend/default/impl/spine_compute_reduce_impl.cc) | 按操作与类型准备 NC、CN 及所需收集路径的候选。 | 判断归约域能否直接表示为二维视图。非连续多轴可能需要先收集到临时区。 |
| [Runtime MatMul](../src/backend/default/impl/spine_compute_matmul_mmt4d.cc) | 按目标、dtype、`mb/nb/kb`、块内布局和 epilogue 选择打包核与矩阵核。 | 根据 M、N、K 和批广播更新分块、补齐与工作区。传入真实 K，K 为零时生成零值或 bias 结果。 |
| [DirectConv](../src/backend/default/impl/spine_compute_conv2d_direct.cc) | 固定通道、卷积参数、打包格式、padding 策略和核。 | 按输入空间尺寸计算实际 padding 和输出范围。相同输出宽度也可能对应不同的起始偏移。 |
| [Slice](../src/backend/default/impl/spine_compute_slice_impl.cc)、[Split](../src/backend/default/impl/spine_compute_split_impl.cc)、[Concat](../src/backend/default/impl/spine_compute_concat_impl.cc) | 按固定秩规范化轴并选择拷贝核。 | 检查切片或分段范围，刷新偏移与各输入输出的物理行距。由布局计划决定是否跳过物化。 |
| [View](../src/backend/default/impl/spine_compute_view_impl.cc) | 保存参数来源和静态参数。 | 根据推形结果确定目标几何与实际映射，判断是否需要复制。 |

**归约方向与单列优化。** 扩展 Softmax 接口中，N 是完整归约长度，C 是本次调用处理的独立分布数。
NC 处理 `[N,C]`，CN 处理 `[C,N]`。输入输出分别传入字节偏移和二维字节步长，末尾为 `(c, n, workspace)`。
例如 `[2,6,1]` 的 `axis=1` 仍选 NC。只有 `c == 1` 且输入和输出沿 N 都连续时，
内核才可复用 CN 行实现。FP32 输入沿 N 步长为 8 字节、输出为 4 字节时仍走列计算。
Reduce 的单列只有一个结果，判断连续性只需看输入的 N 方向。工作区按原入口的契约申请。
[扩展 Softmax](okf-helper/references/nn.md#spe_softmax_nc--spe_softmax_cn) ·
[扩展 LogSoftmax](okf-helper/references/nn.md#spe_log_softmax_nc--spe_log_softmax_cn) ·
[扩展核与公共核的区别](tile_compiler/spe_kernel.md)

**矩阵打包与补偿。** `transB` 决定从原始权重的哪个轴读取 K，`perm_inner` 决定块内顺序。
从 `[K,N]` 或带步长的 `[N,K]` 视图打包时，结果必须满足同一 RHS 契约。
调用 v2 kernel 时传入当前基址、有符号字节步长和 epilogue 偏移。
IME2 `m16n32k16` 的 INT8 REQUANT 在单个 K 块、有 bias、输出零点为零并采用完整 INT8 截断范围时可走单面板特化。
B 的零点非零时，特化也必须应用 `rows_sum` 行补偿。验证时让两行的和不同，连续跨过 `kb` 两侧并覆盖 K 为零。
[MMT4D v2](okf-helper/references/nn.md#mmt4d-v2) · [Pack v2](okf-helper/references/transform.md#pack-v2) ·
[跨 K 块的非对称量化测试](../test/backend/default/runtime/pitched_layout_contract_test.cc)

### Default DeformConv

`ResolveDeformConv` 校验源图的 NCHW 形状、偏移图和常量参数。导入器仅为当前节点转换 X 与 offset，
保留原分支和外部布局。Default 专化先确定计算精度，再上提常量 W 的转换和打包。
`SPACEMIT_EP_DENSE_ACCURACY_LEVEL=0` 时 FP16 输入使用 FP32 计算，Y 恢复原始类型。

运行期沿输出位置划分任务。每个任务调用[采样打包核](okf-helper/references/nn.md#spe_deform_im2col_pack_2d)
生成一个 A 块，使用原有 MMT4D 消费所有输出通道。输入、偏移图与输出分别使用自身字节间距。
跨行不连续时拆分输出。每线程预留一个对齐 A 块，若输出通道有尾块则另留补齐后的 FP32 bias 空间。
优先使用本核足够大的对齐暂存，否则使用线程独占的外部空间。算子内部无跨线程同步。
见[派发实现](../src/backend/default/impl/spine_compute_deform_conv2d_impl.cc)及[测试](../test/backend/default/operator/convolution/conv_test.cc)。

### 与 TileCompiler 共享整算子

Attention、SwinAttention、RotaryEmbedding、GridSample、YoloDecode 和 PermuteExpand 使用
[`src/contrib_ops/`](../src/contrib_ops/) 中的同一套计算实现。以 [Attention 适配器](../src/backend/default/impl/spine_compute_attention_impl.cc)为例。

1. `Select` 根据固定属性、类型和目标生成 `Selection`。Default 在 dispatch 内保留它。
2. `BindPlan` 根据本次元数据生成可独立保存的 `Context`。复制执行需要的属性和几何，
   只借用进程内长期有效的函数或核表。绑定返回后，临时的 Selection、描述符及数组均可销毁。
   Attention 和 RotaryEmbedding 还用 `Prepared<Context>` 返回每个 worker 的工作区需求。
3. `Forward` 只读 Context，另行接收本次数据和执行资源。多个已绑定的 Context 可以交替使用，
   同一个计划的所有 worker 返回之前不得覆盖它。

Default 的每个 dispatch 都有自己的 Context。TileCompiler 保持 `XXXPrepare` / `XXXForward` 外层接口，
由每个调用点保存 Context。站点通过运行时分配和释放，`Site<Context>` 必须满足标准布局且可平凡复制。
工作区地址归调用方管理，不写入可缓存的几何。

Default 的普通 Attention 在 `ReDispatch` 时根据逻辑任务数和每核 TCM 预算选择计划。
`WorkspaceBytes()` 计入共享的打包 V、分数矩阵和每个逻辑任务的私有切片。私有切片须容纳独立回退。
`Run` 还会检查本次上下文、网格与对齐，单任务预运行仍走独立路径。
见 [Attention 调度](tile_compiler/operator_call.md#default-attention-schedule)和[定向验证](testing/README.md#default-rank-and-attention)。

涉及共享状态时同时验证两种入口，详见[调用点上下文](tile_compiler/operator_call.md#调用点上下文)和
[共享工作区用例](../test/contrib_ops/shared_workspace_test.cc)。

### 工作区与线程同步

对于每次运行的临时缓冲，推荐在 redispatch 计算容量和对齐，通过 `WorkspaceBytes()`
报告外部工作区需求。按 worker 划分写区域，按 `context` 提供的实际容量和对齐使用 TCM，
并在需要时使用已规划的外部切片。调度选择与实际绑定采用同一份容量计算，包含足够的尾部读写范围。
执行器在运行前分配中间张量。同一执行层的各 Item 分别借用独立的对齐工作区切片，
每个切片容纳该 Item 的共享部分和所有 worker 的私有部分。`Run` 根据本次切片的起始地址构造 kernel 参数。
切片只能在层间同步后复用，整个工作区按各层对齐后总量的最大值分配。常量准备只在单次执行期间持有工作区。

worker 应按互斥的逻辑输出范围工作。完整归约域、输出尾块和无任务 worker 也要考虑。
同一个 Item 内若用 barrier 交接数据，所有参与的 worker 按同一阶段到达 barrier。
多 worker 前向执行沿分支深度优先调度，仅把由同一直接前驱同时放行的 Item 放入同一层。
执行器只在相邻执行层之间同步。同层的下一个 Item 可以在其他 worker 完成当前 Item 前开始，
因此算子间的数据依赖须由 PIR 输入输出明确表达。单 worker 的常量准备路径使用可独立运行的计算逻辑。
[执行器工作区](../src/backend/default/spine_default_graph_executor.cc) ·
[执行分层与工作区测试](../test/backend/default/runtime/executor_lifecycle_test.cc)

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
4. 把固定属性、槽位和首次 dtype 组合的合法性放在准入或创建阶段。重绑检查当前几何，
   执行时检查本次绑定和实际 launch 资源。复用 `SPINE_EXPECT` 和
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
| 前端与 Default 准入 | `SpineOpManager` 直接复用 `IsDefaultNodeSupported` 作为 ORT 接管和 Default 校验的唯一真相源，无需单独维护第二套前端白名单。 |
| Default 准入与导入 | `CheckAndLegalizeDefaultGraph` 允许的源合同都可导入，其结果在 PIR 中可推导并消费。 |
| PIR 方言 | 通用 op 通过生成列表登记，手写 op 在 `RegisterOperatorDialect` 登记。 |
| Default 注册 | 在 `OperatorManager` 的注册表中以完整 `pd_op.*` 名称登记 `OperatorSpec`，覆盖准备和物化 op。跨文件使用的具名选择工厂在 `operator_def.h` 声明。 |
| Dispatch | 在 `impl/operator_dispatch.h` 集中声明 `Create*Dispatch`，实现在同族 `impl/*.cc`。 |
| 编译与链接 | `spine_operator_impl` 收集 Default 的 `*.cc` 和 `impl/*.cc`。能力校验由独立 target 编译。扩展 kernel 的注册与架构构建条件也要匹配。测试源文件在测试 CMake 显式添加。 |

按工厂契约选择注册方式。

- `SingleOutput<CreateCastDispatch>` 要求一个结果且第 0 个输入存在。
  第 0 个输入与结果同型时使用 `SameTypeOutput<CreateGatherDispatch>` 等适配器。
  索引或量化编码可以有独立的类型。归一化的单输出工厂用 `Normalization` 校验其专有端口。
- `MultipleOutputs<CreateSplitDispatch>` 将完整的输出规格数组交给工厂。
  `DynamicQuantizeLinear` 的量化值、scale 和 zero point 也走这条路径。
- `pd_op.assign_value` 用专用工厂从 PIR 解码字面量，校验零输入、元素数量和宽度。
  `pd_op.clip` 优先识别编码槽位，再区分整数及 FP64 Clip 和普通浮点路径。
- 要求通道在末轴的空间算子显式指定 `LayoutRule::kChannelsLast`，例如
  `{ &SameTypeOutput<CreateResizeDispatch>, LayoutRule::kChannelsLast }`。其余使用默认布局规则。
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
| 准入和拒绝条件 | 在对应 `test/backend/default/operator/<family>/` 算子测试中验证 domain、opset、属性、dtype、shape 及静态控制输入；涉及 ORT 准入时，在 `test/framework/` 用最小 ONNX 用例确认实际分区。 |
| 运行状态复用 | 用 `RunGraphSequence` 在同一执行器上换地址、内容或形状。覆盖同签名重绑，以及受支持的形状 A → B → A。断言每次的输出值和元数据。 |
| 内存布局与工作区 | 在 `runtime/` 按风险验证独立的输入/输出 pitch、padding、尾块、视图存活期或 worker scratch。用哨兵或实际 reader 检查未写区域。 |
| 共享前端或优化器 | 在 `test/optimizer/` 从源图验证共享 Pass 的形状、匹配条件和产物；整模型编译和数值验证走 `test/e2e_models/`。 |
| 内核实现 | 在统一的 `spacemit_ep_test_spine_kernel_ext` 中用 `--gtest_filter` 选择对应 scalar/RVV/IME2 测试，覆盖 dtype、尾部、对齐和工作区组合。 |

[测试目录与目标](testing/README.md) ·
[Default 测试工具](../test/backend/default/operator/operator_test_utils.h) ·
[共享 Pass 用例](../test/optimizer/)

直接测试调度时，先声明 [`PirItems`](../test/backend/default/operator/pir_item_fixture.h)，再用 `Wire` 创建 Item。
夹具拥有 Program，测试持有各 `DLTensor`，用同一描述符连接生产者和消费者。
仅替换地址和运行数据时直接调用 `Predict`，改变几何或 worker 数时先调用 `KernelReDispatch`。
完整图的缓存切换和计数检查见[动态形状验证](development.md#验证-default-动态形状)。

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
    -C "session.disable_cpu_ep_fallback|1 session.qdqisint8allowed|1 optimization.disable_specified_optimizers|WeightBiasQuantization"
```

按改动范围做 riscv64 交叉构建及 K1、K3 定向验证。板端使用本次构建和部署的产物，
确认设备负载满足项目验证要求。模型的精度结果记录 case、参考输出、容差和实际后端。
先看具体失败位置和分区。dispatch 名用于确认选中的计划，存在运行时回退的实现还要结合 trace、调用计数或断点核对实际路径。
[构建和板端验证](../.agents/skills/build-verify/SKILL.md) ·
[ONNX runner 参数](tools/onnx_test_runner/README.md) ·
[调试参数](configuration_reference.md#调试与-profile)

### 常见失败从哪里查

| 观察 | 优先检查 |
| --- | --- |
| ORT 未分给 EP | 候选图导入诊断、`IsDefaultNodeSupported` 判定、分区子图自洽性检查、节点过滤、分区分数，以及 ORT 是否已改写域或布局。 |
| ORT Compile 报后端不支持 | 实际 fused graph、Default 校验及其控制输入的可用性。 |
| 分区编译或首次动态形状准备报 Item 或 kernel 缺失 | 看专化后 PIR 的准确名称、准备 op、`OperatorManager` 注册及当前构建的 artifact。 |
| 只在第二帧或换 shape 后失败 | 检查是否缓存了旧数据地址、shape、pitch、输出容量或 workspace。对比容量 1 的 redispatch 路径和历史命中时的恢复路径。 |
| 多 worker 或带 pitch 才失败 | 检查逻辑坐标到字节地址的映射、输出划分、尾部读写、scratch 对齐和所有 worker 的同步顺序。 |

按[风险协议](../.agents/shared/risk.md)决定提交或交接，按[工作记录](../.agents/shared/run.md)列出支持范围、主要注册点、已执行命令和未验组合。
