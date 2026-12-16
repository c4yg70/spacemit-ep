# TileCompiler 的 SPMD Halo 规则

本文记录统一窗口分析、halo 所有权与 kernel adapter 的当前规则。
当前完整规范为 [tile_geometry.md](tile_geometry.md) 和
[tile_tensor_offset_model.md](tile_tensor_offset_model.md)，新增感受野算子须按这两个
契约声明逻辑读取和存储证明。

## 当前显式窗口分析

`framework/spine_group_window_plan.h/.cc` 提供纯分析函数 `AnalyzeGroupWindows`。
输入为不变的组 DAG、完整逻辑形状、固定的逐算子分块计划和组外可见结果。PIR 张量类型保留完整的逻辑形状。
分组时将各成员的标称分块、工作线程网格、每线程分块数、切分顺序和对齐写入 `spine.operation_tile_plan`。
`ReadOperationTilePlan` 按逻辑类型验证各自的决策，不会将主输出的决策复制给所有成员。halo 由分析推导。
克隆时保留类型及固定的执行属性，决策缺失或格式错误会显式失败。每个值分别记录标称区、需求区、物化区、定义区、迭代区及静态容量。组外可见结果另存归属区。
每次读取按原始操作数槽位和访问 ID 保存请求区与语义有效区。重复引用同一 SSA 值不会合并槽位。

分析沿拓扑逆序传播完整的 producer 执行窗口，使用 `DescribeTileAccess` 和
`RequiredInputRegion` 的共同访问契约。所有已支持的算子族都显式声明访问。
新算子族未注册时必须明确报错，不能猜测恒等映射。`ProjectLegacyHalos` 仅从最终窗口投影
before/after，不运行另一套 halo fixpoint。

**临时空间的标称宽度由生产者分块计划确定，移动原点取决于消费者的访问关系。** 例如 H=18 的生产者经 k3s2p0 得到 H=8。
使用两个工作线程时，生产者标称长度为 9，消费者为 4。第二个临时窗口为 `[8,17)`，容量为 9。
如果将生产者自身网格的 `[9,18)` 作为标称区再与需求合并，容量会无故增至 10。串联步长和共享生产者同样遵守此规则，不能只检查首个分块的窗口。

分组搜索、输入提取和预算分析使用 `AnalyzeGroupWindowFootprint`，
lowering 使用 `AnalyzeGroupWindows`。两者共用私有 `AnalyzeGroupFrames` 静态核心：
先确定移动 frame、容量、访问和所有权，再投影所需表示。footprint 只保存 capacity、
逐原始 operand/access 的 tile 0 requested shape、boundary slice 和 halo；只有完整 plan
生成符号 nominal / required / materialized / defined / iteration 区域。常量投影仍使用
冻结 tile plan 的坐标函数和公共 `IntersectRegions` / `RequiredInputRegion`，不重新推导
逻辑形状或复制仿射公式。搜索不构造 worker 符号树，也不改变既有 plan、prepare
和 schedule cache 的完整 key。逐 access 同时保存完整执行需求 `requested_shape` 和
冻结 nominal 输出对应的 `nominal_requested_shape`；两者调用相同 descriptor 和
`RequiredInputRegion`。既有 unscheduled operand-0 DDR surcharge 仅用后者，避免
把窗口迁移变成成本政策调整；实际提取、容量和覆盖仍使用完整执行需求。
`ComputeGroupHalo` 独立算法已删除，before/after 仅来自
同一 frame 的公共投影（完整 plan 的兼容入口为 `ProjectLegacyHalos`）。预算保留的 `PropagateInputTiles` 是基类唯一兼容 adapter，
通过 `DescribeTileAccess`、`ReadLogicalShape` 和 `RequiredInputRegion` 推导；
同一槽位的多次访问取包围盒，属性槽和缺省槽仍保留原位置。原子算子在搜索和冻结物化阶段都使用 `grid=1, k=1`；每个
结果的容量取自自身逻辑形状，Split 不再借用第 0 个结果的分段大小。

共享静态分析器在使用描述符前检查操作数索引、输出索引和缺省操作数。收集完描述符后，在反向遍历窗口之前，拒绝秩、分块数或工作线程网格不兼容的内部张量读取边。
原子计划保留原有豁免。这里只是提前检查已有归属规则，通过的候选仍须验证标称读取范围的包含关系和完整的移动坐标系。两个公开投影共用该实现，评分端不再单设几何规则。

传播移动坐标系前，逐一检查固定计划是否满足各算子的 `FullOutputAxes` 约束。
受限输出轴不能出现在 `tile_axes` 中，否则以 `WindowPlanRejection` 拒绝候选。
Softmax 和 LogSoftmax 用该约定保证归约轴完整，同时切分独立轴。
其输入访问将同一轴声明为 `kFull`，但完整读取输入和完整拥有输出是两个独立条件。
未切分轴的物化已提供完整的静止域，无需针对归一化额外扩展 halo 或全局传播归约角色。

候选验证使用静态移动坐标关系与相对端点包含关系，一次证明所有 active tile：
完整静态逻辑轴覆盖该轴所有 semantic-valid 请求，移动轴则必须属于同一 frame，且
producer 的相对区间包含读取范围。外逃结果仅提供 owned core；非空间轴不能通过
扩大 halo 绕过跨 worker 所有权。搜索仅捕获显式 `WindowPlanRejection`；缺少 metadata、
陈旧 shape、未注册 descriptor 和算术溢出仍直接失败。`Verify()` 保留为显式诊断，
枚举冻结 grid 和一个 inactive tile；候选搜索不运行这项穷举检查。

`boundary_inputs` 保存共享的语义有效读取包围范围和第 0 个分块的 extract 属性。它不限制 DDR 存储。
组输入的物化区和定义区仍为完整逻辑域，每次操作数访问独立映射实际请求。
完整读取可覆盖对同一输入的局部读取，例如 SE 的 GAP 和门控，但仍保留两个访问 ID 及各自用途。打包 MatMul 的右操作数和偏置显式提供完整底层存储范围。
N 尾部预处理会复制整个偏置向量，不能只声明当前输出的 N 分片。打包分块的精确读取仍按固定调度的访问记录计价并生成代码。

`ModuleInit` 中的 pack、col_sum 和 `pd_op.assign_value` 使用专属准备接口。pack 和
col_sum 完整读取原始 runtime operand，`assign_value` 直接从属性取得字面量，没有
张量读取。这些算子的准备接口只在 init 环境可用。
同时可用于 runtime 的 copy、cast、算术、col_scale 与 DQ 保留各自的显式描述，init
以完整输出域实例化。准备闭包由 `IsConstantPreparationOp` 决定，注册访问描述不会
扩大该闭包或允许 init-only 算子进入 group search。

预算 adapter 和候选 footprint 的常量几何通过 `SimplifyTileExpr` 的不可变常量路径
求值。普通 Int64 / Bool 标量字面量与访问器共用带检查的精确标量运算，
不重建临时 binary IR 或重复访问已折叠操作数；其他类型保留原有 factory/folder 路径。
`RequiredInputRegion` 的常量与符号坐标仍使用同一映射公式和中间溢出检查。
全字面量空状态不构造临时 OR 树，但即使前轴已空或 empty=true，后续每轴仍须验证；
空请求也不能绕过 descriptor 校验。Bool 两侧仍立即求值，常量 Select 只求值选中分支。
这些表示开销优化不修改共享输入、候选、费用或冻结事实；没有另一套静态映射算法。

区域的整体空状态由 `TensorRegion.empty` 独立保存。符号空条件不再重复嵌入每个轴的
size；轴字段只在区域非空时表示数据范围，调用方通过 `RegionIsEmpty` 同时检查整体
标记和零长度轴。静态已空请求仍返回零长度轴，并在坐标算术前短路。此表示避免连续
intersect / access mapping 把跨轴空条件反复展开，候选和 lower 继续使用同一份区域语义。

符号几何仅作精确幂等收敛：相同 interval / region 的 intersect 与 cover 复用输入，
对纯整数和 Bool，重复的 And、Or、Min、Max 项按原次序去重。相等判断保留变量的 name、
type、tag 和 bounds，不能隐藏互相冲突的证明声明；Call、Load 和浮点不参与这些规则。
`RegionIsEmpty` 保留整体标记和全部轴条件，不把 unknown 当成非空；rank-zero 的空状态
与静态空域零轴约定保持。此收敛不移动指针、算术或 guard 的执行位置。

临时空间的物理容量仍覆盖标称范围。执行窗口根据同一 `AxisRoleMap` 裁剪
非空间轴的活跃尾部，空间 halo 仍完整物化。分配形状和步长不从裁剪后的范围推导。`InstantiateTileRegion` 将计划符号替换为实际 worker/tile
表达式并作公共几何化简，lower binder 无需重建坐标关系。

窗口计划的独立单元测试（`tile_compiler_window_plan_test.cc`）已删除：它断言的是
plan 内部量（独立 tap、显式容量、冻结 physical shape），而这些量的可观察后果由 E2E
模型块承担——halo 是否正确由 A1/A2 的跨 tile 数值与 A4 的 SE→DW halo 断言暴露，
容量与裁剪由前端 `CompleteSpatialResidualCanShareOneGroup` 与 `TileCompilerOpTest`
的 caller-port 分组断言暴露。本节描述的规则本身不变；语义模型的构造方式仍来自共享
builder，经过真实 importer/frontend/Stage2/grouping。

## 输出归属与物化

工作线程执行分配给自己的批次内已固定的分块 ID。空间分块可同时切分 H 和 W，两轴规则相同。生产者结合标称容量策略，物化覆盖所有消费者请求的区域。
一值多用时取请求并集的包围盒，不累加 halo 宽度。只有空间轴可物化 halo。全通道归约不能把其他线程的通道条带标为通道 halo 再读取，不兼容的候选会被拒绝。

组外可见结果仅拥有核心区与自身逻辑域的交集。即使 DDR 已分配完整空间，也不允许重叠写入或在组内读取该线程定义区之外的数据。
内部临时空间的逻辑原点可以为负，物理偏移相对于自身物化原点计算，必须落在已计入预算的分配范围内。

`TileOutput` 分别提供迭代区、定义区和可选的归属区。绑定器证明存储对这些区域的包含关系，拒绝生产者数据不足的情况。
仅调用辅助函数无法证明 lowering 合法。每个规范化读取谓词及生成的序号循环都必须满足校验约定。

## 输出块与地址换算

所有循环使用非负序号。
`MakeOutputAxisBlock` 计算 `begin = iteration.begin + ordinal * solved_step` 和活跃元素数。
无论宏步长是多少，逻辑窗口起点只加一次。
已移除 `LoopAxis::min`、`SpanHaloWindow`、`HaloWindowBlockBase` 和 `halo_origin_in_base`。

已有 `allow_macro_steps_with_halo` 和 `ConstrainLoopAxisForHalo` 限制仍属于调度策略。
它们不编码地址原点，也不允许 lowering 重新选择已固定的调度。容量以静态输入显式传给声明器，不从尾部裁剪后的运行时计数反推。

每个张量使用自身的布局映射、原点及物理步长。置换先按描述符映射输出块，再计算源地址。
逐通道卷积将通道块的逻辑 C 映射到输入的逻辑 C，普通稠密卷积则声明全通道输入读取。不能将一个临时张量的物理 C 当成另一个张量的输入坐标。

存储地址统一按下式计算。

```text
element_offset = sum((logical_point[a] - storage.origin[a]) * storage.strides_elements[a])
byte_offset = sizeof(dtype) * element_offset
```

Bufferization 已将 Slice/Concat 的底层字节偏移应用到视图基址，规范化时不再重复叠加。逐元素合并要求每个操作数和输出均有线性映射与连续物理步长。逻辑广播轴或跨步视图保留必要循环。

## 消费者填充与内核适配器

输入逻辑域外的采样点属于语义填充。域内采样点要求生产者提供实际可用的数据。缺失图数据时返回 `InsufficientDefinedRegion`，不能用分配容量、填充值或地址钳位代替真实数据。

`NormalizeWindow2D` 从共享访问映射推导有效输入平面、相对窗口起点及必要的存储谓词。各 ABI 适配器按现有内核约定使用这些信息。

- Im2col 和直接打包接收同一局部坐标系内的基址及相对窗口和填充参数。步长与相位只应用一次。
- 逐通道卷积及窗口池化在已有 DDR 或临时存储上使用行表。空行和有效列范围用于表示无效采样点。填充不会作为普通存储零值计入平均池化的分母、最大值累加器或逐通道卷积 FMA。
- 1×1 `spe_pack` 路径不检查下界。有效输入跨度和输出位移须同步调整，确保跳过前置填充时不会把真实列移入相邻输出槽。首地址和尾部读取数量均有界。
- 逐元素和复制内核只接收经证明的线性跨度，其 ABI 不隐式检查边界。

该坐标模型不引入稠密特征暂存。直接按行读取、参数准备、内核选择和现有宏步长限制的职责划分保持不变。内核 ABI 仍在内核注册表中声明，适配器不改动它们。

## 空分块与证明范围

未激活分块经过求交、求包围盒和访问映射后仍为空，包括完整读取、广播读取与零秩标量。halo 不会重新激活它。组按固定分块数保护分块执行。线程预处理仍有独立的生命周期和活跃线程保护条件。

`VerifyInvocationCoverage` 在固定的工作线程和分块网格上证明所有完整绑定。
`VerifyBlockAccess` 及 `VerifyPointwiseAccess` 使用已认证的输出序号边界证明新引入的块谓词。谓词未知即失败，不能假定成立。

`VerifyTileOrdinalScopes` 检查每个算子生成的序号使用点。
优化前，`VerifyTileLoopBounds` 检查完整分组（含预处理和外层网格）以及各初始化函数体。
实际 `For` 循环必须支配匹配的序号并位于声明的左闭右开区间内，禁止嵌套网格名遮蔽。实际外层循环范围还须证明符合当前 C 生成器的 int32 计数器限制。
之后不再通过另一轮 IR 改写添加 halo、移动原点或重建完整形状。

## 验证职责

几何验证将请求范围与独立枚举的采样点比较，并检查空区域和标量行为。窗口计划验证覆盖固定容量、消费者覆盖范围、一值多用和非法归属。
存储与调用验证覆盖独立原点、跨步别名、槽位标识、字节和元素单位、缺失数据、序号作用域及缓冲区边界。

端到端测试以独立数值参考验证带填充的卷积、非线性生产者、平均池化计入或排除填充、最大池化负输入、QDQ 编码、Resize 采样、通道尾部和视图复制。
线程数覆盖 1、2、4、8，包括空闲线程和每线程多块。已准备输出的用例重新绑定调用方缓冲区并检查输出保护值。
执行规范及可用套件见[构建与验证指南](../../.agents/skills/build-verify/SKILL.md)。


### Permute 矩阵分块

Permute 在规范的外层轴及矩阵分块轴上保留输出轴映射。生成坐标系规范化前只扩展一次 halo。
固定的 128×128 分块轴允许在 max_scale=1 下扩展。内核逐块裁剪有效范围，不读取填充。
随后经步长证明的 `[H,W]->[1,H*W]` 坐标系不能再次扩展 halo，其中的单例轴只表示规范化坐标，不产生新的归属。
宽度不完整或任一端关系无法证明时，保留原来的逐外层行暂存坐标系。通过完整原区域覆盖和扁平坐标双射证明跨越原行边界的块，无需扩大输入需求区。

直接置换只含外层循环轴。
搜索将每个矩阵维度的 `before+after` halo 显式传给 `DeclarePermuteSchedule`，按完整的直接读取矩形计价。
通用扩展仍对外层轴扩展一次。暂存路径的 M/N 轴直接用通用扩展，忽略这些增量。lowering 已提供实际活跃矩形，故增量取零。
两种算法都能保持 `scheduled_read_operands={0}` 有效，完整计入被替换的组输入读取，包括矩阵 halo。

### DepthToSpace 全域边界

DepthToSpace 注册已有的禁止合并接口，输入轴均为 `kFull`，完整结果由一个工作线程物化。
算子计划包含 `tile_count=1` 和 `parallel_grid=1`，显式注册零临时空间预算。
`VerifyWholeOperand` 在每次活跃调用上证明声明的 PIR 输入域与绑定的逻辑域相同，且存储和可用区均完整覆盖。
仅验证求交后的访问可能掩盖输入裁剪，不能证明该算子合法。`VerifyWholeOutput` 要求每次活跃调用都产生完整结果。
输出非空保护条件支配未激活线程上的所有指针表达式和复制循环。测试单独验证该条件与原子计划，仅比较数值可能漏掉重复写入相同内容的问题。


## 运行时 MatMul 参数的底层存储

在 `matmul_mmt4d` 中，左右操作数的自由轴按转置标志映射到输出 M/N，所有收缩轴始终完整。
可选的操作数 2 是 `[N]` 偏置向量，保留完整底层存储。其他张量槽不会隐式作为尾处理参数接入。
特化从右操作数推导 N，与逻辑输出核对，再将 FP16 偏置规范化为 float AddBias ABI。lowering 拒绝偏置不是 FP32 的异常特化算子。

即使输出沿 N 切分，偏置也要有完整存储，因为内核用全局 `n_start` 索引偏置，N 尾部预处理会复制整个逻辑向量。
右操作数的自由轴随输出分块变化，打包分配使用共享的标称分块容量，打包读取使用分块内的 N 块序号。活跃的符号尾块仅控制有效源读取。
DDR 输出采用固定标称计划，TCM 输出使用包含已分配 halo 的物化容量。


## 独立 ReduceMean 的访问

每个工作线程都将规范化后的归约轴按 `kFull` 读取。仅保留的输出轴映射到独立切分的输入坐标。`keepdims` 只改变输出轴编号，不改变归约归属。
NC/CN 内核直接读取已绑定输入，Mean 因此声明零临时空间。若分段的物理归约跨度无法展平，bufferization 必须将其物化。
逻辑轴连续不足以证明物理连续。这里与其他有布局约束的消费者共用 `AcceptsSectionStorage` 检查存储是否合法。

## ConvTranspose 逆步长边界

`conv2d_transpose_mmt4d` 将 N 声明为映射特征轴，H/W/C 均完整读取。
`RequiresBoundaryFeatureInput` 为真，内部生产者只提供本地分块无法满足请求。即使每个输出线程拥有互不重叠的分块，仍须物化 DDR 边界。

该访问采用保守约定。与正向卷积窗口相比，`ih=(oh+pad_top-kh*dilation_h)/stride_h` 还要求精确整除。
现有轴映射代数不能表示这种逆步长相位。lowering 先检查整除性和原始输入边界，再将各采样点的源列区间收窄到输出所属线程的范围。
区间长度为零时不构造指针，也不调用数据内核。特征和打包权重指针均显式处理分组及通道切分。输出不跨线程累加。

四个数据缓冲区和 FP16 零行缓冲区均为输出所属线程私有。Col2im 接收原输入大小、当前列原点和范围、采样点区间、全局输出原点和范围及独立的元素步长。
不得从物理间距还原逻辑大小，也不得从输出填充推导输入大小。

Gather 要求边界输入，不属于 ForbiddenMerge 原子复制。被选输入轴完整读取，其余输入和索引坐标显式映射到输出轴。
因此即使只有一个标量索引，输出也可由多个线程处理，所有线程切分都由现有输出区域划分决定。不新增 Gather 临时缓冲区，也不在内核级再次分区。
