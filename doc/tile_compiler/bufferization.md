# Group 间 Bufferization

`RunSpineBufferization` 在 `RunGroupCluster` 后、group lowering 前规划 DDR
和 Init 存储。组内 TCM Tensor、prepare 副本和 kernel scratch 继续由 group
lowerer 及后置 TCM 分配器管理。

## 流水线

| 阶段 | 产物 |
| --- | --- |
| Stage 2：特化、epilogue、预处理 | `_2_pir.txt` |
| Stage 3 的轴角色与分组 | `_3_pir.txt` |
| Stage 3 后：Bufferization | `_3_bufferization.txt` |
| Stage 4 的组 lowering、函数组合与模块构建 | `_4_ir.txt` |

新 dump 包括 Buffer 所有权、外部端口、容量、视图 shape/dtype/stride/字节偏移、
forward 区间放置和逐 group 复制动作。规划与分组后的 PIR 属于同一次编译；PIR
边界或类型变化后必须重新规划。

Stage 3 的区间打分与 Stage 4 的 group lowering 由同一个临时线程池并行执行
（`TileCompilerOption::compile_threads`）。Bufferization 本身**不并行**：全局 arena、
view 生命周期与字节偏移是全局不变量；并行阶段只读它的结果。Group 之间的值→名字表
（`SpineValueNames`）在扇出前按程序序建好并只读共享，因此并行 lowering 不会给同一个
值在不同 group 取到不同的名字。

Stage 4 composer 直接只读各 group 的参数、临时空间和临时 buffer 元数据，按值
合并参数并重映射临时空间的参数索引；元数据收集不复制整份函数。用于构造结果与
循环变量替换前的既有 `IRCopy(LoweredFunc)` 调用保留，每 G 个 group 共 G+1 次。
该复制接口当前共享 `body_block`，本流程保持这一语义，不提供 statement 树隔离。

Group lowering 的写出核验从实际 `body_block` 一次收集循环名及 Evaluate 中带
`spe.kernel` 标记的直接 Call 的 Tensor `write_args` 名，供各 op 按原元数据顺序核验。
事实在第一个需要检查写出的 op 处才收集，保留缺少 tile id 或 store 名的快路径；
不从 store 元数据推导实际写出。遍历保留 For、If 两分支和其他 statement 子块，
名称仍使用 `NormalizeStoreName` 规范化；每个 op 分别检查自己的循环名与所有输出。
元数据、tile plan、origin/extent、空体与 body kind 的检查顺序、缺循环/缺写出的
诊断保持不变。并行结构与 scratch 越界仍独立验证，事实不跨验证调用缓存。

## 存储与视图

```text
PIR Value -> ViewId -> Tensor / BufferView -> BufferId -> 字节存储绑定
```

分组过程中 PIR 张量类型保留完整逻辑维度。`extract_tensor` 引用完整源描述符，读取需求属性不缩小类型。
普通组内临时空间稍后按 `GroupWindowPlan::capacity_shape` 分配，初始化及边界描述符保留既有的完整存储布局。

`SpineBufferPlan` 描述底层字节存储，不带 Tensor dtype 或统一 shape。
`SpineBufferView` 描述类型、shape、元素 stride 和相对 Buffer 的字节偏移。
一个 Buffer 可以承载不同类型、rank、shape 和 stride 的多个 Tensor。

每个 View 有独立的 CINN Tensor/带类型 ir::Buffer 兼容描述符。描述符名称由稳定
ViewId 生成，IRCopy 保留该名称；显式名称到 ViewId 表负责解析，不通过名称推导
alias。同一 View 的跨 group 用途使用相同描述符，不同 View 不因底层 Buffer 相同
而合并参数。

```text
view_base = buffer_base + offset_bytes
address(i) = view_base + sizeof(dtype) * sum(i[a] * strides_elements[a])
```

静态偏移在运行时视图绑定应用一次，DDR 兼容描述符的 `elem_offset` 为零。
`TileStorageView.origin` 与 `TileOutput.iteration_region` 负责动态逻辑位置和执行窗口；
寻址为 `view_base + sizeof(dtype) * sum((logical[a] - origin[a]) * strides_elements[a])`，
不重复应用静态 alias 偏移。完整契约见 [tile_tensor_offset_model.md](tile_tensor_offset_model.md)。

非空视图的包围跨度为：

```text
span_bytes = sizeof(dtype) * (1 + sum((shape[a] - 1) * strides_elements[a]))
```

零秩 PIR 值在视图中保留 `shape=[]` 和 `strides_elements=[]`，存储跨度为一个元素。
兼容 CINN 的张量使用 `[1]` 底层存储，`BindTileStorageView` 保留标量的空逻辑维度。
标量与单元素视图之间的 Reshape 共用同一存储元素。BOOL 和 UINT8 同样遵守这一规则，两者各占一字节，PIR 类型仍有区别。
长度为零的维度不会获得标量存储轴。分配前必须先确定未知的秩。

跨度用于容量检查，不等于实际访问集合。两个 channel 分段可以具有相交的包围
跨度，同时逐 pixel 访问不相交。共享不是数值类型转换，cast/QDQ 仍由对应 op 执行。

## BSSC stride 契约

对 `[B,H,W,C]`，以字节为单位：

- 必须满足 `HStride == W * WStride`。
- 不要求 `WStride == C * sizeof(dtype)`。
- 不要求 `BStride == H * HStride`。

BufferView 保存元素单位，等价条件为 `sH == W * sW`，不要求 `sW == C` 或
`sB == H * sH`。C 轴保持已有 NHWC 连续访问约定。Split/Concat 继承真实 pitch，
不按分段的逻辑 shape 重算稠密 stride。已有 pack 格式及连续 prepare operand
保留其布局，feature 视图的规则不自动推广到权重和预处理 operand。

## 外部端口与视图动作

Graph 输入输出都是调用方持有的 Buffer，在规划开始时作为固定锚点登记。
容量固定为外部端口声明的大小，派生视图越界直接拒绝，不能扩大调用方容量。
每次 Forward 在执行首个 group 前绑定本次 inputs/outputs 指针；较早的 concat
生产者也通过本次输出基址寻址。外部 Buffer 不参与无关内部临时量的复用。

- **输入 Split**：从输入 Buffer 正向派生分段，继承 stride 和分段偏移。内部消费者
  直接读取视图；内部 Value 不改变外部输入所有权。
- **静态正步长 Slice**：导入时读取整数 initializer，规范化负轴和负索引、
  裁剪上下界并验证输出 shape。BufferView 的切片轴 stride 为源 stride 乘以 step，偏移增加
  `Σ(start[axis] * stride[axis] * element_bytes)`。H/C 切片满足消费者布局时
  alias；缩窄 W 导致 `sH != newW * sW` 时物化。长度为 1 的轴不参与连续性
  判定，因此 `[1,4,8400] -> [1,2,8400]` 保持零复制。固定外部输出仍需复制
  到调用方 Buffer。显式 steps 必须来自已折叠的整数 initializer，且每项为正；省略时为 1。
  输出长度按区间长度除以 step 向上取整，验证最后一个采样点不越界；
  零步长、反向和空结果不在该视图契约内；地址及 stride 算术必须可表示。分段存储族重定向仍仅接受单位步长。
- **Slice 到 Concat 的复制转发**：在最终视图与额外输出确定后、arena 分配前，
  私有、单消费者 Slice 物化可以并入后续 Concat 的复制。Concat 直接从原始
  strided section 读取，保留偏移及物理 stride；Slice 不再复制，Concat 复制仍保留。
  两段动作必须完整同 shape/dtype，且没有额外 destination start。共享、导出、
  alias、受保护 section 或源与目标重叠时保留原计划；从 Slice 到 Concat（含端点）
  的 kernel 写入与复制目标都必须和源不相交。分配器按改写后的动作延长源生命周期。
  此规则不改变分组、TCM 驻留或 kernel 输出布局契约。
- **输出 Concat**：从输出 Buffer 反向建立目标分段，合法的内部生产者直接写入。
  固定在其他输出或无法重定向的来源使用分段复制。直接写入成功的分段不重复复制。
- **调用方端口适配（前端）**：绑定 graph input / graph output 的 concat 操作数与 split 结果先由
  前端 `ExternalPortCopyPass` 换成 `pd_op.copy` 的产物，因此这里的「无法重定向来源」只剩经视图 op
  传递的间接情形；直接端口的分段搬移不再进入原子视图组。
- **已有公共存储的 Concat**：地址关系一致时重建整体视图。不同外部端口不能强行
  合并，因此 `input -> split -> concat -> output` 仍保留必要搬运。
- **Reshape**：按实际 stride 的连续区段推导新视图；非稠密不意味着一定复制。
  不能直接 alias 时，在最终目标 Buffer 上构造与源同 shape 的稠密写入视图，
  复制后通过最终 shape 的视图提供结果，不增加中转分配。
- **重复输出**：每个端口保留独立目的视图和必要写入。

复制通过 `SpineCopyAction` 描述形状和数据类型均相同的两个视图及窗口归属，由统一的存储复制 lowering 调用 `spe_memcpy` / `spe_memcpy2d` 实现。
Reshape、Split 和 Slice 保持原子分组。独立 Concat 也按原子方式执行，沿用完整窗口的 DDR 别名或复制逻辑。
组内 Concat 在输出不逃逸且访问映射、所有权和 TCM 容量均满足要求时，可加入多算子组。
此时 lowering 将各输入分段显式写入组内 TCM，组内消费者须在组结束前读取。该结果不能作为组或图的输出。不符合条件时沿用原 DDR Concat 路径。
组内 Concat 实际读写数据，其访问参与覆盖和同步规划，不能当成空函数体的视图。
独立 Concat 的完整窗口复制默认只由第 0 个分块执行一次（调用方端口的边已由前端替换为 `pd_op.copy`，见上文）。
**例外**：空体 view op 的复制集合无读写依赖，且完整窗口复制可证明为单条静态长度的连续拷贝或静态行数的二维跨步拷贝时，分别按连续元素段或行段分给
全部 worker（各段互斥，由执行规划在后续存在存储冲突时插入 barrier 定序），语句发在 tile guard 之外，详见
`op_strategy.md` 的复制一节。普通计算的额外输出复制继承该输出 tile 的归属。
View op 是否为空以最终 lowering 函数体的执行效果为准。带复制的 group 保留执行，
其真实源/目标读写参与同步规划；是否插入 barrier 取决于后续组的存储冲突。

Group 输出通过 insert 的目标和 yield 连线解析，不按 insert 遍历序号匹配结果。
Atomic op 保留每个结果的完整 shape，包括未导出的不等长 Split 分段。

## Split / Slice 分段存储族重定向

内部计算结果经同 channel 轴的 Split、静态单位步长 Slice 或它们的组合形成的视图，
统一表示为普通 producer 的 ViewId 加根相对 channel 起点。Slice 的负索引已由导入器
按直接父 shape 规范化，组合链只累加这些已规范化起点；不按根 shape 重新解释索引。
只有实际 BufferView 与正向 Section 方程相符的边才是 alias：首次 `PlanViews(false)`
尚未记录 copy，不能用空 copy 列表认定 Slice 没有物化。

同一个 Concat 中，来自该 root 的全部操作数必须构成唯一连续区间，按源区间顺序
完整覆盖根逻辑 C 一次。设各源区间起点为 `u[i]`，目标前缀为 `t[i]`，从首段取
`q=t[0]`，验证 `u[0]=0`、相邻分段无缺口及 `t[i]=q+u[i]`。不等长分段和非零 q
均支持；缺段、部分覆盖、重排、重复或交叠 selected 区间保留原复制。两个不同
Slice ViewId 指向同一区间也算重复，不能只按 Value 去重。

通过后 root 保持原 shape/C，改用 Concat 输出的物理 stride 和 q 对应的基址。
所有中间和旁路 Split/Slice view 一起更新；未选入 Concat 的只读 Slice 可以与
selected 区间重叠，R/R 重叠不是写冲突。普通 producer 仍写完整根逻辑域，绝不
将逻辑 count 扩大成物理 pitch，也不为了只选取部分 Slice 而裁剪 producer。

当前范围是内部 forward source/target、单结果普通 writer、rank-4 BSSC 或 rank-2
末轴 channel、静态正 shape。外部锚点、额外导出、不支持的 view、跨轴裁剪或实际
物化的旁路 view 使整族回退；Slice 自身原有 H alias/W 物化规则保持不变。

`AcceptsSectionStorage` 默认允许，但对以下输入 slot 显式校验步长契约：
- `pd_op.attention` / `pd_op.swin_attention` 的输入 slot `0..2`（Q/K/V）：3 输入 `attention` 要求 rank 3 或 4，
  `swin_attention` 与带 mask 的 4 输入 `attention` 要求 rank 4；均要求最内轴步长为 `1`、
  行轴（rank 3 为轴 1，rank 4 为轴 2）步长为正且各外轴步长正且无重叠，
  与 `AttentionForward` 的 `Packed<T>` 契约对齐，避免步长视图静默退化到 `Reference<T>`。
- `pd_op.rotary_embedding` 的输入 slot `0..2`（数据为 rank 3/4，cos/sin cache 为 rank 3）：
  均要求最内轴步长为 `1` 且外轴步长正且无重叠。
- `pd_op.permute_expand_single_axis` 的输入 slot `0`：要求 rank 4、末轴步长为 `1` 且外轴步长正且无重叠。
- `pd_op.permute_single_axis` 的输入 slot `0`：当命中转置微核路径（`PermuteMoveAdmissible`）时，
  要求矩阵输入行轴 `max(from, to)` 步长为 `1`（或长度为 `1`）且外轴步长正且无重叠。
- `pd_op.mean` / `pd_op.sum` 的输入 slot `0`：归约轴区间需保持物理连续。
- `Softmax`/`log_softmax` 输入 slot `0` 从规范化后的 axis 开始（含 axis）需连续；
  `YoloDecode` 输入 slot `0` 从 axis 1 起连续——这是布局无关的「除 batch 外全密」，
  `data_format` 的 NCW 与 NWC 都满足，算子自己按声明的轴序解释这两根轴。前缀轴可以有 padding；
  singleton 轴不移动地址，不要求其 stride，后缀尺寸和乘积需合法。
其他 Op、辅助参数和输出仍默认允许，不恢复全局 dtype/rank 白名单。通过不替代 lowering 自身契约。

LayerNorm 在进入默认接受分支前还会检查特征输入槽 0、输出槽 0 及仿射参数槽。
归一化后缀必须能合并成一个正通道步长，仿射参数要求单位步长，长度为 1 的轴忽略步长。`LayoutAccepted` 检查实际生产者的结果槽及每个消费者。
拒绝输入别名时保留紧密存储和原复制操作，写入者到 Concat 的重定向不兼容则在提交事务前拒绝。前缀允许有填充，逻辑长度不会扩展到目标间距。
lowering 仍独立检查覆盖。



普通逐元素 concat 生产者使用 lowering 提供的 `SupportsStridedPointwiseOutput` 能力。
一元、二元及 Cast（包括逐张量 Q/DQ）可以写入任意静态正秩、内轴连续的行主序带间距视图。
检查依据实际内部地址跨度（含行间隙），拒绝重叠与算术溢出，与轴角色无关。逐轴 Q/DQ 沿用原布局路径。
仍须检查消费者布局、外部或共享所有权、完整调用覆盖以及分配和生命周期。
此输出能力不扩大前端支持的秩，也不扩展 Split/Slice 族重建或 reshape 逆变换。

多个反量化后沿解码器位置轴 concat 时，各反量化可继承 concat 目标布局及其分段偏移。
此时 bufferization 无需生成 concat 复制操作，公共根存储的生命周期从第一个重定向写入者开始。
算子当前优先选用位置优先布局（NWC），每段占一组连续的行，写入时沿用 concat 步长并加上起始行偏移。
通道优先布局（NCW）中，每段占每行的一段列，还需考虑行距，因此仅该布局需要支持带间距的写入。两种情况下，各分支的缩放系数、零点和逻辑范围均独立于共享物理布局。

`LayoutAccepted` 在普通 producer 重定向和 view alias/join 的提前返回之前，按
该 ViewId 的真实 consumer slot 检查候选完整 view；整族事务的最终检查仍保留。
对于非空间行张量，`LayoutAccepted` 除原有的 rank-4 BSSC（`sH == W * sW`）与 rank-2
末轴 `kChannel` 外，同样放行 rank-3 序列张量（如 `[B, S, C]`，末轴为 `kChannel`、
最内轴步长为 `1` 且满足 `HasNonOverlappingPositiveStrides`），使 3D QKV `Split(axis=2) → Attention`
等场景无需物化拷贝即可直接以跨步视图读取。
Concat→YoloDecode 检查的是 Concat 完整输出，而不是把 CW 条件传给每个上游
section。YoloDecode runtime 原有按每轴 byte stride 读取的能力保持不变，CW 是
此处的 planner 准入策略。最终输入可以直接共用 Concat 目标，但上游 materializing copy 仍可能存在。
Split/Slice 整族规则仍不扩展 rank-3/Reshape 反推；上述普通 pointwise writer
准入与整族重建范围独立。普通 DDR writer 和保留下来的 copy 才参与写集合；
Split/Slice 纯 view 不重复计为 writer。复用 `BufferViewsDisjoint`（在
`spine_zero_copy_analysis.{h,cc}` 独立模块中维护）的对称行网格证明检查实际
W/W 和同 op R/W；对于 whole-op，输出步长需先经 `SupportsStridedWholeOperatorOutput`
校验，且同 op R/W 与多输出 W/W 同时检查包围字节区间不重叠，以对齐 group lowering
中的 `VerifyWholeOperatorStorage`。

规划使用未 materialize 的私有状态副本重放同一 `PlanViews(true)` 和额外导出逻辑，
验证全部相关访问后一次发布源及整族 view。失败不改变原计划，既有合法 ordinary
producer 直写仍保留。成功的 root 使用普通 producer ViewId 保留身份，按逆 group
稳定顺序选择目标；后续普通重定向也必须维护已批准的存储关系。最终正向重放不能
更改锁定的输出布局或引入未证明的 alias。全部关系在分配和并行 lowering 前冻结。

新增诊断 `section_root=... concat_view=... accepted/rejected: ...` 出现在现有
bufferization dump 中。它描述规划决策；最终是否零复制仍以实际 copy 和 lowered
body 为准。目标提前存活、较宽行间距和更短 pointwise 向量段可能增加 arena 峰值
或调用次数，复制量减少不代表整网耗时必然降低。

## 由复制操作推导的目标约束

零复制视图规划、分段存储族重定向、由复制推导目标约束、单消费者切片复制转发、布局检查和不相交证明都在 `spine_zero_copy_analysis.{h,cc}` 中实现，由 `RunSpineBufferization` 调用。

完成前向视图规划和额外输出复制后，每个完整窗口的 `SpineCopyAction` 都形成一个目标请求。
请求与引入它的算子无关，Reshape 导出和 Concat 分段共用一个求解器。
组成员、线程划分和内核调用形状仍由调度决定，共享 DDR 缓冲区不代表 TCM 融合。

第一种逆向关系是完整逻辑 Reshape。
规划器找出源缓冲区唯一的非视图写入者，核对元素数、数据类型、基址偏移及实际步长，证明复制源是其完整 Reshape，再将目标步长反推到写入者的逻辑形状。
仅有相同的 BufferId 无法证明这一点。部分切片、多个写入者、源由外部持有、导出冲突或逆映射无法表示时，保留原物化方案。

每个请求都在独立计划上求解。规划器重定位写入者、固定目标锚点、重建所有前向视图和复制操作，再检查原存储族中的每个成员及其消费者。
Split 和 Slice 后继沿用已有正向公式，保留的旁路复制继续读取更新后的物理源。
只有全部已锁定布局保持有效、实际写与读及写与写的访问互不重叠、未新增逻辑复制且复制总字节数严格减少时，才接受事务。已提交的源成员和目标锚点对后续请求保持锁定。
每个成功请求锁定其写入者并至少移除一次复制，因此无需任意设置迭代上限即可收敛。

带间距的 Permute 目标由 lowering 能力旁的 `SupportsStridedPermuteOutput` 判断是否支持。
转置输出矩阵行必须连续，外层步长为正且不能重叠。对单字节 `int8` 转置也如此。
输出步长非默认时，`LowerPermuteSingleAxis` 通过 `spe.permute_vector_only = 1` 清除 `ime2`，暂存路径按目标 DDR 行距逐行散写。
WholeOperator 目标由 `SupportsStridedWholeOperatorOutput` 检查。
对 `PermuteExpandSingleAxis` 要求秩为 4，最内层 `strides_elements[3] == 1`，外层步长为正且无重叠，与按间距写像素的路径一致。
回放时还要验证整算子的读写及多次写入的包围跨度互不重叠。这里是让实际写入者写入受支持的目标，不能将所有算子一概当成元数据视图。
实际行为仍以原有直接或暂存 lowering 和内核 ABI 为准。规划器对通用轴移动采取保守判断。

重叠检查（`BufferViewsDisjoint`）可对称地从任一视图的正行步长选择公共行周期，证明两者的字节偏移在周期内的余数集合互不相交。
它也支持 `[N,C,H,W]` 与 `[N,C,HW]` 等不同逻辑秩。每个外层步长必须为周期的整数倍，每个内部包围区间都须落在单个周期内，不得回绕。
不能证明不重叠时拒绝事务。所有运算均使用 `spine_zero_copy_analysis` 中带检查的维度和字节辅助函数。

求解收敛后再安排内存区位置。目标的生命周期从最早重定位到此处的写入者开始，外部容量保持固定。因此移除复制可能提高内存区峰值，须分别评估复制量与分配峰值。
转储以 `destination_constraint writer=... saved_copy_bytes=...` 记录获准请求。

单视图 `SpineBufferView` 层中，每个值仍描述一个带步长的缓冲区。
任意分段的 Concat、跨不兼容间距的 Reshape 以及访问范围跨工作线程边界的消费者都无法用单个跨步视图表示。
可按下文的分段分块复制规则处理，逐消费者验证布局合法性、所有权和完整生命周期，否则直接物化。

已批准布局验证通过后，临时 TCM 指针声明先按首次写入阶段排序，再按物理偏移排序。从未被 `ir::Call` 写入的缓冲区按物理偏移排在最后。
临时名称中的进程地址后缀不参与排序。放置、生命周期及内核调用保持已批准的顺序，避免无关的编译器堆活动通过声明顺序影响生成代码的寄存器使用。

## 分块复制算子的分段读写

`spine_copy_composition.{h,cc}` 在 `RunSpineZeroCopyAnalysis` 内部运行，位于写端目标约束和切片复制转发之后、内存区分配之前。
它反复应用以下两条对称规则，直到收敛。

1. **读端分段组合（`ReadSegments`）**。
   若所有实际读取者都是已实现分块复制的消费者（`SupportsSegmentedTileCopyInput` 支持组内 TCM `pd_op.concat` 和满足 `!PermuteMoveAdmissible` 的通用轴 `pd_op.permute_single_axis`），则可绕过由复制写入的内部缓冲区。
   计划归属 `(consumer op, operand slot)`，将互不重叠的逻辑操作数矩形映射到物理源叶节点。
2. **写端分段组合（`WriteSegments`）**。
   若所有实际写入者都是已实现分块复制的生产者（`SupportsSegmentedTileCopyOutput` 支持满足 `!PermuteMoveAdmissible` 的通用轴 `pd_op.permute_single_axis`），且实际读取者全是互不重叠的普通复制，则可绕过由复制读取的内部缓冲区。
   计划归属 `(producer op, result slot)`，将互不重叠的逻辑输出矩形映射到物理目标叶节点。

生产者和消费者种类按物理复制操作及内核的实际读写确定，与算子名无关。其他消费者、生产者及外部绑定保留物化。

两个方向共用几何引擎（`MatchSplitLayout` 与 `DecomposeInterval`）。
读写视图可直接匹配规范秩，也可通过改变秩的 `Reshape` 拆分规范轴（含单例轴）。每个求交后的规范区间分解为互不重叠的子区域，保留精确的物理叶节点步长。
读端支持 `kernel_writer + copy_writer` 混合缓冲区，将内核写入区域保留为指向自身的叶节点，删除复制并将复制写入区重定向到上游。
写端须证明在闭区间 `[producer.epoch, copy_reader.epoch]` 内，每个目标叶节点都与其他未删除的写入和全部读取不相交，且该输出槽的所有叶节点两两不相交。
外部端口别名、Init、坐标组合有歧义、不支持的旁路读写以及分组转储都会固定现有存储。
每槽展开的分段数和单个算子的读写分段数乘积均不得超过 16 个叶节点（`kMaxReadSegmentsPerOperand`）。

lowering 将物理叶节点绑定到 `LoweringOperand::copy_sources` 和 `TileOutput::copy_destinations`。
原张量只保留逻辑元数据，被替换后不再作为设备函数参数。调用验证器检查分段覆盖是否完整且无重叠，并为每个物理绑定独立保存快照，不依赖可选的整次调用快照。
物理叶节点注册为 DDR 函数参数，防止临时缓冲区识别逻辑将其误判为 TCM 临时空间。
`CopyOperandRegion` 将每对源和目标展开一次，与已规划的分块区域求交，在固定工作线程网格上复用已有的逐元素覆盖证明。

生成的调用引用真实叶张量，因此物理依赖分析能精确识别 RAW/WAR/WAW。
内存区分配跟踪非视图计算算子、保留的复制、分段读源、分段写目标和初始化算子的实际运行时访问。启用 `enable_group_dump` 时保留保守的组边界活跃区间。
没有运行时读写者的 `kForward` 缓冲区会改为 `SpineBufferOwner::kUnmaterialized`，占用零字节。
若未物化的缓冲区进入运行时复制、读写分段或前向槽位绑定，`Verify()` 和 EmitC 会显式失败。
诊断记录 `tile_read_composition` / `tile_write_composition`、删除的复制字节数及每条 `read_segment` / `write_segment` 边。
内核 ABI 不变。

## DDR 复用与 Init

内部 forward 需求使用确定性的 largest-first 区间放置，闭区间端点重叠时不能
复用相同字节。相关视图先建立共享关系，再保守合并其存活区间；首版不在这些
相关视图的空隙中继续放置无关数据，不做通用仿射访问搜索。

最终 forward 分配是一个字节 Buffer，所有内部视图通过偏移访问；不同 dtype 的
独立需求可以在生命周期不相交时复用相同字节。放置记录单独保留用于冲突校验。
DDR 对齐采用 executor 的 `SPINE_CACHE_LINE`；与 TCM 共享纯区间放置函数，TCM
自身仍使用原有对齐和指令级生命周期。

Init/Prepack 使用独立的 ConstantBuffer 字节内存区，与 Forward 内存区共用区间放置和视图绑定规则。
按 Init PIR 算子顺序建立闭区间。Forward 使用的打包权重、偏置、缩放系数和 colsum 等延长到 Init 终点，因此彼此不复用。
仅供 Init 使用的 DQ/Cast 等临时结果在最后一次读取完成后可将存储复用于后续结果，无需数据类型或形状相同。

Init 的 reshape/flatten/squeeze/unsqueeze 在 Forward 视图规划和分配前使用带检查的 `ReshapeStrides` 规则。
兼容视图共享已准备的根存储，同时保留各自的 PIR 值、ViewId、形状和 Tensor 描述符。
通过显式的视图到源关系解析 `InitOrigin`，最终内存区偏移相同不能证明来源相同。所有别名使用都会延长共享根的生命周期。
仅在 Forward 使用的别名也会使根保持到 Init 终点。

目标特化后，Bufferization 按 `constant_bindings.sources` 顺序为每个 Init 来源分配 `external_index`。
主机 Init 按此顺序确定数量和临时指针数组。数据已释放的声明不分配槽位。
仅处理元数据的 lowering 可省略数据，但实际调用 Init 前会校验每个仍在使用的来源。
Forward 的 `constant_index` 仍标识预处理内存区中的视图。

仅供 Init 的视图可从零字节基址借用不可变的原始初始化器。若该视图被 Forward 使用，则先物化到 Init 自有存储，后续兼容视图可共享这个根。
布局不兼容或目标固定且独立时，沿用原有按源秩复制的路径。借用别名不会写入 EPC Forward 常量记录。
无实际操作的别名仍注册 Tensor 描述符，不生成虚构的预处理写入者。

Init 读取通过显式来源确定完成状态，校验数据类型、字节基址和跨度一致后绑定真实生产者槽位。IR Tensor 仍保留别名形状和步长。
Forward 保留每个视图自己的常量槽。构造请求和按当前 IR 执行 EmitC 时，都要求在读取预处理结果前存在已执行完的实际生产者。
预处理范围仍声明实际复制目标及 lowering 的真实写入，严格检查写入是否精确、生产者是否缺失及语句是否完成。

EmitC 的 `constant_allocation_blocks` 序列化该规划。Init 只分配一次 arena，在执行
首个预处理调用前绑定所有 `constant_buffer[index] = base + offset_bytes`，每个
Prepack 调用只填充对应视图。Init/ForwardPrepare 使用相同的分配代码生成逻辑。
Init 调用依赖校验仍按实际 lowered statement 的完成顺序；常量索引是视图身份，
不表示生产顺序。常量 arena 持有到 executor 生命周期结束，不与 Forward arena 复用。
`_3_bufferization.txt` 同时输出常量 arena 容量和 `constant_placement` 生命周期。

## EmitC 生成单元的文件划分

一个 region 的 EmitC 产物包含一个头文件和两份源文件，写入该次编译的 `<stem>.d/` 目录。
ORT 在后端合法化前按各 fused subgraph 计算内容指纹，作为 region id 和生成符号的后缀。
临时文件路径还包含进程 ID 和编译序号，使内容相同的 region 或并行编译的执行器各自使用独立目录。

- `<hex>.h` 装载两份源文件共享的全部定义：kernel 声明、`cinn_min`/`cinn_max`、
  `kSpinePackPadZero`、`kSpineFillVal_*`。两份源都 include 它；头里唯一的**定义**是那两组
  常量，它们是 `static`——每份源各自持有一份副本。不能用 `inline`：`kSpineFillVal_*` 的
  类型不是平凡可构造的，`inline` 会引入动态初始化和守卫变量，生成产物由宿主 `dlopen`
  （同一进程里会装好几个），初始化期经 GOT 读它会在第二次 dlopen 时段错误；而且这些名字
  不带 region id，两个 region 不同的填充值会共用先加载的那一份。
- `<hex>_init.cc` 只装 `SpineTileCompilerInit_<hex>`：常量 arena 的打包。
- `<hex>.cc` 装 `SpineTileCompilerForwardPrepare_<hex>`、`SpineTileCompilerForward_<hex>`
  和 ABI 戳 `SpineTileCompilerABIVersion_<hex>`。两份源之间没有任何符号引用。

划分的理由是这两份源不是同一种代码：Init 在宿主 GP 核上跑一次，把权重打进常量 arena；
Forward 在 CC 核上跑每个 tile。HOST_CXX 自动取当前系统 PATH 中的 g++/clang++，
HOST_MARCH 按当前执行架构确定；DEVICE_CXX / DEVICE_MARCH 可通过 provider options、
环境变量或 EPC CLI 覆盖，默认值结合执行模式、机器架构和 backend 解析。
编译器只有 host/device 两种角色：rv64 时 HOST_CXX 等于解析后的 DEVICE_CXX，
包括外部指定的编译器；x86 的 HOST_CXX 仍独立自动选择。host/device ISA 参数分别确定。

x86 JIT 的两份源都使用 x86_64 kit；x86 EPC 的 Init 使用 x86_64 kit，Forward 使用
riscv64 kit。rv64 JIT/EPC 都使用 riscv64 kit。kit 在 `ccpkg/lib/<machine>` 下，
共享 `ccpkg/include`；`target.txt` 仅包含 `machine`、`kernel_caps` 两项。
`kernel_caps` 始终包含 `scalar`；K3 为 `scalar,rvv,ime1,ime2`。
DEVICE 默认 march 固定为 `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`，
由运行时 DEVICE_MARCH 覆盖，不依赖构建 toolchain。
解析先于 lowering：schedule 与 Forward EmitC 使用同一个 device inventory；Init 使用
host inventory 与 host arch，但复用已经确定的 device 权重布局、block 和常量 arena。
x86 交叉编译和原生 RISC-V EPC 都在 ORT 创建 Session 时完成导出。编译器只加载并执行
Init，链接 Forward 后校验其 ELF，再把产物交给导出器。设备端 Runtime 负责加载 Forward、
校验 ABI 并执行 ForwardPrepare 和 Forward。

链接拓扑按用途分：非 EPC（进程内运行）两份目标文件链成**一个 so**；EPC 下各自链成
**一个 so**，Init 那份只活在编译期临时目录，不随 bundle 发布——运行时不调用 Init。
ABI 戳放在 Forward 源里而不是共享头里：它必须在 loader 打开的那份 so 里恰好出现一次，
而头里的 `inline` 定义没有任何 odr-use，编译器不会发出来。

<a id="emitc-runtime-context-与内存所有权"></a>

## EmitC 运行时上下文与内存所有权

宿主与生成代码共同 include `spacemit_epc_core.h`，使用公共的
`mlir::speir::SpineCompilerRuntimeContext`（ABI 1）；类型不属于 region namespace。
`SpineTemp` 和 `MakeSpineUnaryConfig` 由共享 context 头提供。
整算子描述符 `DLTensor` 来自 `spacemit_ep_core.h` 引用的 DLPack 头。
每个 region dispatch 仍持有独立 context 和 `internal_executor`。
`constant_buffer`、`intermediate_buffer` 是 `void**` 连续指针表，对应的 `int64_t`
`constant_buffer_count`、`intermediate_buffer_count` 表示视图槽位数，不表示字节数或初始化状态。
表中元素仍是已规划的 `arena_base + offset`；指针表本身不进入 bufferization 的容量或偏移规划。
`contrib_operator_ctx` 是同形的第三张表，但表中元素**不是** bufferization 规划的视图：
每个槽位由该调用点的 whole operator 在自己的 Prepare 里用裸分配器申请，Init 负责清零、
发布与在下一代边界释放。它的 count 是 whole-operator 调用点个数。契约见
[operator_call.md](operator_call.md#调用点上下文)。

指针表与张量 arena 都通过 context 的 `alloc_with_id_fn(handle, id, size_bytes, memory_type)`
分配。宿主的 `noexcept` 本地回调直接调用 executor 的 `AllocateDataWithId`，异常返回
`nullptr`；生成代码不通过同名动态符号分配，因为 SpeRT 的弱 `spine_alloc_with_id`
会忽略 executor 与 ID，无法保证管理和复用。executor 提供宿主可写、worker 可读写且满足
数据对齐的内存，并拥有所有分配；context 只借用地址。

| 分配 | request/codegen 的具名 ID | 大小 |
| --- | --- | --- |
| Forward arena | `kForwardArena = 1000` | forward 规划容量 |
| Constant arena | `kConstantArena = 2000` | constant 规划容量 |
| Constant 指针表 | `kConstantPointerTable = 3000` | `constant_count * sizeof(void*)` |
| Intermediate 指针表 | `kIntermediatePointerTable = 4000` | `intermediate_count * sizeof(void*)` |
| Whole-operator 槽位表 | `kContribOperatorCtxTable = 5000` | `contrib_operator_ctx_count * sizeof(void*)` |
| Whole-operator 公共工作区 | `kContribOperatorWorkspace = 6000` | `grid_size * max(site.worker_bytes) + 63`（仅当存在非零外部工作区需求） |

ID 在每个 region executor 内独立，互不推导。codegen 验证 arena 与指针表 ID 全局唯一、
每张表 `[0, count)` 的绑定完整且唯一、视图偏移合法，并拒绝无视图或非正容量的 arena。
count 非负，表大小同时受 `INT64_MAX` 和目标 `SIZE_MAX` 限制；目标指针大小由生成源的
`sizeof(void*)` 计算并通过 `static_assert` 校验。零槽位发布 `nullptr + 0`，不分配零字节表。

- Init 校验参数后，先用当前仍发布着的槽位表对上一代 whole-operator 上下文调用 `free_fn`，
  再失效两张旧表，以局部常量表完成分配、全部视图绑定及预处理，同时申请、清零槽位表，
  成功后才发布 constant 指针和 count（以及槽位表指针和 count）。Init-only 临时量仍按
  原有生命周期复用 arena。
- ForwardPrepare 失效 intermediate 表，验证 constant 表与槽位表，分配或复用 forward
  指针表及 arena；每次都重新绑定全部视图，成功后才发布 intermediate 指针和 count。
  随后按站点序号调用每个 whole operator 的 Prepare（宿主线程、早于任何 launch），
  每个站点只分配自身元数据块并记录对齐后的单 worker 外部工作区需求，任一返回非 0 即整体失败并返回 `-3`。
  全部站点成功后调用通用基建入口
  `mlir::speir::speoperator::BindContribOperatorWorkspace(runtime, kContribOperatorWorkspace)`，
  按全部站点的最大单 worker 需求一次性通过 `alloc_with_id_fn` 分配并绑定共享外部工作区（需求全为 0 时不分配）。
- Forward 校验 ABI、执行参数和三表 count/空指针条件，逐站点校验槽位非空并把槽位读进
  局部量。lambda 只捕获两张表地址、槽位局部量和输入输出参数；不复制整表，也不提前
  展开每个 tensor 指针。

Init/Prepare 尝试前，宿主将 `prepared_` 清为 false；只有 Prepare 成功才置 true。
`initialized_` 单独记录 Init 成功，Init 失败后必须重新成功 Init 才允许 Prepare，
即使该 region 没有常量。参数/ABI 错误返回 `-1`，分配失败返回 `-2`，异常返回 `-8`。
失败后的已分配块由 executor 保留供重试复用或析构释放，不承诺恢复旧 arena 内容。

`free_with_id_fn(handle, id, buffer)` 是三参数 `noexcept` 回调，宿主当前提供空实现；
生成代码在正常、失败和退出路径均不调用它。实际释放在 executor 析构阶段统一发生，
将来启用 free 必须重新定义所有权契约，不能替换成 SpeRT 的四参数直接释放接口。

当前 ABI 1 保留一对**普通分配**钩子 `alloc_fn(handle, size_bytes, memory_type)` 与 `free_fn(handle, buffer, memory_type)`，分别对应执行器的 `AllocateData` 和 `ReleaseData`。
这类内存不按 ID 复用，不做零初始化，仅登记在执行器的分配记录中供析构时兜底清理。整算子在 Prepare 期间用它申请调用点上下文。
生成的 Init 在切换到下一代时用 `free_fn` 逐一释放上一代的最终非空槽位。这是生成代码中**唯一**调用 free 的场合。两类钩子不可混用。
`alloc_with_id_fn` 返回的内存只能由执行器销毁 ID 表时释放，不得交给 `free_fn`。
串行执行的整算子 Prepare 可在成功分配并构造更大的单块后发布替换槽位，再调用普通 `free_fn` 释放旧块。失败时保留旧槽位和元数据。
块内各线程的临时空间通过检查过的偏移和步长定位，不得另建需要嵌套析构的自有分配。Init 或 EPC 销毁时只释放最终发布的块。
调用方在重新 Prepare 成功后须重读槽位。

Init、Prepare、下一次 Launch、重建及销毁必须等待前一次 Future 完成。两张表、arena、
输入输出参数数组和 JIT artifact 都必须覆盖异步执行生命周期；executor 的分配锁不保证
表重绑定与 Forward 并发安全。两个独立 context 不能共用一个固定 ID 命名空间的 executor。

## 诊断和验证

带 stride 的 group dump 按逻辑索引收集字节后调用既有 dump hook，避免读取相邻
分段和 padding 空隙。收集发生在原有 dump barrier 窗口内，仅诊断开启时执行。

验证使用保留的四类 TileCompiler 测试。`BuildViewBlock` 的 split/concat case
（`kSplitConcat`、`kSplitReshape`、`kOutputConcat`、`kMixedOutputConcat`、`kBatchGap`）
覆盖外部输入 Split、内部生产者直写外部 Concat、独立分支输出所需的混合复制、
strided reshape 导出，以及 batch 间距大于逻辑 H 平面跨度时的寻址；
`BuildExternalPortConcatBlock` 覆盖 caller 端口物化，其分组结论由
`TileCompilerOpTest.CallerPortCopiesGetTheirOwnTiledGroup` 断言。
ConcatSplit、YoloV8Block 和预处理输出测试覆盖 FP32、FP16、QDQ int8、多个消费者和反复重新绑定。
视图块本身按上面的精度例外保持浮点专用。

## Whole operator 边界

[Whole operator](operator_call.md) 保留完整输入/输出 view，使用 bufferization 的实际
base 字节偏移和 stride 构造 `DLTensor`，其 stride 以元素为单位。其输出可以接受已规划的非连续布局，
lowering 必须验证输出元素无重叠且不覆盖输入；不能套用普通 tile 的容量或 halo 推断。

## 分组执行与同步

每组最终 lowering（含存储复制、预处理和临时空间分配）完成后，`AnalyzeSpineGroupEffects` 收集可执行操作及存储读写信息。
执行规划器在区域组合前使用这些信息。逻辑组 ID 保持稳定以便诊断，空组不生成可执行条目。

每次访问通过已固定的 ViewId 解析为物理缓冲区、字节偏移、形状和字节步长。内存区偏移只应用一次，因此别名视图及复用的内存区间都参与同一套依赖检查。
读读重叠无需同步。除非能证明字节区域互不相交，写后读（RAW）、读后写（WAR）和写后写（WAW）都需要屏障。
行距相同的行分段即使包围区间重叠，也可不枚举行就证明互不相交。对于可能互为别名的不同外部指针，不能仅凭偏移证明不相交。
只有明确的分配证据才能排除线程私有的临时空间，无法解析的共享访问按不透明访问处理。

规划器保留上一次统一屏障以来的全部读写效果。每个可执行组都与这组待处理效果比较。若发现冲突则插入一道屏障，重新开始收集。空组既不插入屏障，也不清空待处理效果。
未知调用保留执行，并按保守顺序处理。这样可覆盖仅凭相邻组 ID 或 PIR 边无法推导的非相邻依赖和物理存储复用。

对依赖关系 `{G0,G1} -> G2 -> {G3,G4} -> G5`，若每对并行组的存储相互独立，执行计划如下。

```text
Run G0, Run G1, Barrier, Run G2, Barrier,
Run G3, Run G4, Barrier, Run G5
```

所有线程都在分块及线程保护条件之外经过屏障。常规执行不在组末尾额外插入屏障。公开启动接口和 Future 的完成语义不变。诊断转储使用显式就绪屏障和释放屏障。
全部线程完成写入后由线程 0 转储，后续还有其他组时由释放屏障防止过早复用存储。诊断屏障与数据依赖屏障分别标识。

组合器遵循显式的 Run/Barrier/Dump 条目。对已证为空的视图组，不生成专属循环、保护条件、声明、性能分析或转储外壳。
保留必要的外部及初始化根，删除仅供空组使用的内部参数，并重映射临时参数索引。
即使所有组都为空，公开入口仍执行符合 ABI 的空启动，执行临时空间为零，模块和函数依然存在。

SPE 内核参数需要结合上下文分析。行指针数组和尾处理偏置、缩放张量的构造函数本身只生成元数据，但出现在内核读参数中时属于内存读取。
原地内核可以读写同一存储，故不能从读取集合中扣除写入集合。
描述符更新链详见[整算子执行效果](operator_call.md#group-execution-effects)。

## 单次调用内的逐元素暂存

Bufferization 对分段的决策只约束存储，消费者无需直接按该间距计算。
Stage-4 执行细化 pass 可在物理绑定后创建临时紧密分块，无需改写任何 `SpineBufferView` 或外部参数。
别名准入和组读写分析共用 `DescribeSpineStorageAccess` 和 `SpineStorageMayOverlap`。
仅凭内存区标识不足以判断重叠，周期排列的通道分段即使包围跨度重叠，也可能互不相交。外部指针间隔未知时保守处理。TCM 操作数保留原生产或准备生命周期。
暂存用的临时变量使用新名称，纳入常规组分配与读写分析。

细化阶段按完整张量名解析到固定视图。共享内存区的缓冲区名称无法唯一标识视图，因而不能证明相互分离。归属未知或映射有歧义时仍直接执行。
局部临时存储根来自完整的函数临时变量列表。此阶段不重新计算 bufferization 决策。

`PointwiseExecutionPass` 通过 `PointwiseExecutionPlan` 对直接执行和紧密行暂存候选排序。
物化时声明一个行块轴，按顺序执行复制、计算和写回，由 `ApplyLoopSchedule` 生成已确定的调度，不再搜索循环顺序。
按物化后的语句与临时缓冲区检查容量，拒绝候选时恢复原始语句和临时变量列表。

### 逐元素代价校准

`src/paddle/cinn/hlir/spe/pointwise_execution_policy.h` 中的 `PointwiseExecutionCost` 在 K3 A100 上使用真实 TCM、1/2/4/8 个工作线程及 RVV 逐张量 int8 Add 校准。
`ResolvePointwiseExecutionProfile` 检查所选实现、数据类型、语义、硬件和向量长度。
缺少匹配配置时直接执行，仅凭 RVV 命名空间不能证明性能或语义等价。

设行数为 R，列数为 C，向量含 V 个 int8 元素，暂存端点数为 S，行块大小为 T。

- 向量次数为直接执行 `R * ceil(C/V)`，紧密布局 `ceil(R*C/V)`。
- 调用次数为直接执行 1 次，暂存 `ceil(R/T)*(1+S)` 次，另可能有一次独立尾部调用。
- 暂存复制的行数为 `R*S`。
- DDR 流量估计值为 `R * sum(DDR endpoint physical pitches) / 1024` KiB。
- 流式访问估计值在直接执行时取 DDR 估计值，暂存时将对应估计值乘以 `max(0, log2(max(1, T * sum(endpoint pitches) / 4096)))`。

按间距计算的值是经验流量估计，不能当作缓存实际传输字节数。相对误差非负最小二乘拟合从 4/8/16/32/64 KiB 候选中选出 4096 字节的流式窗口。
以微秒为单位的系数分别为每次调用 0.0631754674、每次向量迭代 0.1229017284、每复制一行 0.0067918451、每 DDR KiB × 线程数 0.0045694669、每流式 KiB × 线程数 0.0007834497。
训练相对 RMSE 为 19.37%。保守准入要求估算代价不超过直接执行的 60%，预留约两倍误差的余量。该启发式条件不提供统计性能保证，仍须做整模型配对验证。

候选从 `V/gcd(V,C)` 行起逐次翻倍，受几何条件和物理 TCM 容量限制，可行时也考虑全部行。不使用检测器标识或固定 256 行策略。
目标不支持或线程数超出 1 到 8 的校准范围时保持直接执行。代价按最大活跃行数和配置的线程数保守估算，未精确建模线程空闲或尾部负载不均。

### DepthToSpace 存储

DepthToSpace 物化结果并使用独立于输入的存储，不能视作 Reshape 视图或分段别名。所在组构成全域融合边界。
lowering 使用绑定的 `ByteOffset` 和元素步长，因此保留合法的物理填充间距及非零存储偏移。
按现有视图约定，逻辑域仍从零开始，不能用平移或裁剪后的逻辑域代替完整 PIR 张量。该算子不新增 TCM 临时空间，也不改变部署包格式。

<a id="constant-concat-preparation"></a>

### 常量 Concat 预处理

输入均为常量的 Concat 可连同读取它的 Cast 一起提前到 `module_init`。Concat 结果采用自有的物化存储，不参与前向生产者重定向。
兼容的形状视图可按前述 Init 显式来源规则共享分配，视图不构成另一个 Concat 写入者。
Bufferization 将每个必需分段记录为 `SpineCopyAction`，检查规范化轴、秩、数据类型、非拼接轴长度、完整覆盖及偏移运算。
Forward 复制保留辅助分段视图。
Init 复制保留规范输出 ViewId，并按各轴逻辑元素坐标指定 `destination_start`，使所有分段共享同一个预处理生产者标识。

`destination_start` 为空表示复制两端形状相同，否则将完整源复制到目标内与源同形状的子区域。验证器检查边界，按实际字节跨度检查别名重叠。
通用复制 lowering 将规范目标绑定到源逻辑域并设置 `origin = -destination_start`。
目标实际容量、间距及已有基址偏移保持不变，分段偏移只应用一次。`LowerInit` 读取复制计划，无需检查 Concat 属性。
此方式支持多维跨步分段和一维 Split 偏置向量。含运行时操作数时不能提前，前向 bufferization 沿用已有别名或复制决策。

多次调用的初始化预处理保留一个显式的顶层 `Schedule`，不绑定迭代变量，使用完整的 `BufferRange` 读写声明。
各 Concat 分段复制共用该逻辑生产者，整条语句结束后输出才可用。Init 绑定和 EmitC 都会重新校验当前 IR。
实际访问必须有声明，每个输出都必须写入，不允许嵌套组或分块组，组内不能读取尚未完成的输出。仅在同一个显式生产者内部允许重复写入。
独立调用、普通循环及不同组仍执行单生产者检查。绑定以 SPE 调用为单位，使用相同的目标常量槽和容量。
生成代码时只展开这些已验证的初始化组，保留实际串行循环，常规 Schedule 代码生成不变。别名读取者依据实际 Concat 生产者判断就绪状态。
因此在该生产者尚未完成的 Schedule 内读取别名也会被拒绝。即使请求在 IR 改动前已构建，EmitC 仍检查当前生产者槽的完成阶段。
别名标记不同也不能绕过检查。
