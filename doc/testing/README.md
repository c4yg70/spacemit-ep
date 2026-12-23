# 测试目录结构

[Agent 工作流验证与回放](agent_workflow.md)覆盖工作流检查、OKF 知识包、决策权限和行为场景，单独执行，无需构建 EP。

所有 EP 测试和基准由 `test/CMakeLists.txt` 统一管理，生产库目录不注册测试。
正确性测试需启用 `SPACEMIT_EP_BUILD_TESTS=ON`，基准测试独立受 `SPACEMIT_EP_BUILD_BENCHMARKS=ON` 控制。

```text
test/
  ci_test/                       整模型 CI 与报告
  common/                        共享的图和模型构建器及测试环境
  framework/                     EP 框架、ORT 前端与执行器工厂
  backend/
    default/
      capability/                Default 模型准入和张量语义
      runtime/                   调度、布局、内存规划和工作区
      operator/                  按算子族分组的数值测试
        attention/ convolution/ matmul/ normalization/ pointwise/
        pooling/ quantization/ reduction/ tensor/
    tile_compiler/
      compiler/                  目标平台和符号形状约定
      operator/                  Lowering、ABI 及代码生成约定
      optimizer/                 共享 PIR 前端与目标特化
      e2e/                       旧执行器测试（仅保留源码）
  contrib_ops/                   直接调用整算子的正确性验证
  spine_kernel_ext/              Scalar 和 RVV/IME 正确性验证
  benchmark/
    contrib_ops/                 整算子延迟
    spine_kernel_ext/            内核延迟（RVV 构建）
    tile_compiler/               旧执行器延迟测试（仅保留源码）
  unit_test/                     图属性和能力测试（仅保留源码）
  plugin/                        插件头文件检查（仅保留源码）
  test_files/                    测试模型
```

## 测试目标与构建

| 目标 | `test/` 下的源码目录 | 验证范围 |
|---|---|---|
| `spacemit_ep_test_framework` | `framework/` | 核心类型、图和模型构建器、EP 分区、ORT 导入、执行器工厂 |
| `spacemit_ep_test_backend_default` | `backend/default/` | Default 能力、运行时与算子正确性 |
| `spacemit_ep_test_backend_tile_compiler` | `backend/tile_compiler/` | 编译器、优化器及算子 lowering 约定 |
| `spacemit_ep_test_contrib_ops` | `contrib_ops/` | Attention/Rotary 工作区规划、准备和数值计算 |
| `spacemit_spekernel_ext_*_unit_test` | `spine_kernel_ext/` | 保留已有内核目标及架构限制 |
| `spacemit_contrib*_perf_test` | `benchmark/contrib_ops/` | 整算子先通过参考值校验再计时 |
| `spacemit_spekernel_ext*_perf_test` | `benchmark/spine_kernel_ext/` | 现有 RVV/IME 基准目标 |
| `spacemit_ep_micro_bench_test` | `benchmark/` | 微基准测试 |

上表中框架、Default 和 TileCompiler 的三个 `spacemit_ep_test_*` 可执行程序取代了旧的框架、算子、优化器、分块编译器及其算子测试程序。
共享编译器前端的优化器测试归 TileCompiler 目标，Default 执行器的数值测试仍归 Default 目标。

```sh
cmake --build build/x86_64/Debug --target spacemit_ep_test_framework spacemit_ep_test_backend_default spacemit_ep_test_backend_tile_compiler -j
build/x86_64/Debug/test/framework/spacemit_ep_test_framework --gtest_filter='CoreTypesTest.*'
build/x86_64/Debug/test/backend/default/spacemit_ep_test_backend_default --gtest_filter='*OperatorCast*'
build/x86_64/Debug/test/backend/tile_compiler/spacemit_ep_test_backend_tile_compiler --gtest_filter='*OptimizerResize*'
build/x86_64/Debug/test/backend/tile_compiler/spacemit_ep_test_backend_tile_compiler --gtest_filter='TileCompilerConvTransposeTest.*'
ctest --test-dir build/x86_64/Debug -R '^framework[.]spacemit_ep$' --output-on-failure
```

CTest 注册 `framework.spacemit_ep`、`backend.default.spacemit_ep`、`backend.tile_compiler.spacemit_ep`、`contrib_ops.spacemit_ep` 和原有内核测试名。
TileCompiler 的 CTest 保留此前启用的编译器和优化器用例，算子 lowering 约定仍需用 `--gtest_filter` 显式选择。
用 `--gtest_list_tests` 列举用例，用 `--gtest_output=json:<output-path>` 保存结果。
二进制文件在构建根目录下的相对路径与源码目录一致，无需安装测试程序。

在 K1/K3 上运行前，重新构建并部署 RISC-V 产物。
部署见 [build-verify](../../.agents/skills/build-verify/SKILL.md)，延迟测试命令见[扩展算子基准](contrib_benchmarks.md)。

<a id="default-rank-and-attention"></a>

### Default 高秩形状与协作调度

按上节构建 x86_64 Debug 的 Default 测试目标后，在仓库根目录运行这两组边界用例。

```sh
build/x86_64/Debug/test/backend/default/spacemit_ep_test_backend_default --gtest_filter='OperatorReshapeShapeDerived.*Rank16*:OperatorAttentionSchedule.*'
```

| 用例与源码 | 直接验证的行为 | 结论边界 |
|---|---|---|
| [`PreservesTrailingAxesThroughRank16`](../../test/backend/default/operator/tensor/slice_test.cc) | 运行时指定秩 10 至 16 的目标形状，末两轴为 2、3。逐项核对 shape、dtype 和输出字节 | 验证这条 Reshape 导入与执行路径，其他算子仍按各自约束判定 |
| `RejectsRuntimeTargetBeyondRank16BeforeImport` | 长度 17 的运行时目标向量在 `IsDefaultNodeSupported` 被拒绝 | 不推断分区后可以自动回退 CPU |
| [`CooperatesOnlyWhenShardedKvFitsPerWorker`](../../test/backend/default/operator/attention/attention_test.cc) | 3 个逻辑任务、序列长 145、Dq 11、Dv 19，在 20 KiB 预算下核对协作计划和参考输出 | 重绑至 128 KiB 或 1 KiB 检查恢复独立计划。这两次只断言计划名 |
| `CooperativeTilesCanShareOnePhysicalWorker` | 两个逻辑任务共用一个物理工作线程，核对同步完成和输出 | 验证该网格的执行进展，不能据此推断目标机加速 |

运行 `spacemit_ep_test_contrib_ops --gtest_filter=SharedAttentionWorkspace.CooperativeValuePackingPreservesHeadOrderAndTail`
统计实际全宽打包调用，检查单个物理工作线程承载四个逻辑任务、面板数达到或超过任务数、序列尾行、面板补零及输出保护区。
全宽分支需要 K3 IME2。该用例在 Dv=160 时最大分片仍能放入暂存，Dv=161 时仅部分任务能放下，必须统一回退。

确认过滤器实际命中用例。若要证明[协作计算](../tile_compiler/operator_call.md#default-attention-schedule)确实执行，
在 `attention_impl.cc` 的 `Cooperative` 内记录 QK 和 PV 两处 `worker.sync()` 的到达情况。
按头和查询块核对参与者，包括没有分到输出行的任务。仅看 `DispatchName()` 无法排除运行时回退。

## 覆盖范围

优化器用例按类别分文件，覆盖卷积特化、激活融合、逐元素融合、静态及实数输出 INT8 QDQ 融合、池化规范化和常量准备。
池化导入测试在任何优化前检查局部与全局平均池化、最大池化四种具体类型，包括动态空间维度和固定的预处理槽及编码槽。仅 Stage2 提供调度属性。
用例构造源图和不可变初始化器数据，保留可观察的图输出，检查完整共享流水线的结果，不通过构造或改写特化 PIR 强制得到预期结果。

算子测试按算子族分文件。每种参数组合都是独立命名的 GTest 用例。

- Conv 的 540 个用例覆盖 1D/2D/3D、`f32`/`f16`/`static_int8` 三种精度及 `k3s1p1`、`k3s2p1`、`k1s1p0`、`k5s1p2`、`k5s2p2` 五种窗口。
  每种秩选用 12 组配置，覆盖批大小 `{1,2,4}`、各空间轴 `{7,13,32,64}`，以及通道数 `{16,64,128}`、`group=16` 或 `group=IC` 下全部 12 个合法的 `(IC,OC,group)` 组合。
  重复组合已去除，仍覆盖通道倍率大于一的逐通道卷积。空间维度采用有限的代表性配置，不穷举笛卡尔积。膨胀率是显式参数，在基础矩阵中为 1。
  激活按通道在末尾的布局存储，权重遵循 ONNX 的 `[OC,IC/group,spatial...]`，量化图的偏置使用常量 INT32 DQ。
- 另有 60 个 Conv 用例采用 `Precision::DynamicInt8` 和 FP32/FP16 输出（`dynamic_int8_f32/f16`）。
  源图含 DQ(feature)、DQ(weight) 和 Conv，输出端没有 Q。覆盖各秩、分组和逐通道卷积以及全部五种窗口，采用独立的实数域参考结果。
- Direct 回归测试覆盖宽度尾部 1/15/16/17、KW3/5/7/11、K3 膨胀余数 1/3/5、通道尾部和大于 16 KiB 的物理保护区，结果与独立数值参考比较。
  另有用例覆盖原有二维 5×5、7×7 配置和外层循环屏障处的空闲工作线程。
- ConvExpand 单独使用 `conv_expand_test.cc`，将逻辑 NHWC 形状 `[1,224,224,3]` 和 `[1,640,640,3]` 分别与步长为 2 的 3×3、6×6、7×7 窗口组合，共六个 INT8 用例。
  源图先暴露 NCHW 存储，再执行真实的 NCHW 到 NHWC 转置。
  测试断言命中展开路径，并将每个输出与独立的 NCHW 参考结果比较，覆盖宽度填充和输出通道尾部。
- 常量 MatMul 将批大小 `{1,4,12}`、M/N/K 各 `{32,67,128}` 与 FP32、FP16、静态 INT8 组合，共 243 个用例，覆盖对齐维度和尾部。
  每例都检查专用派发路径和独立数值参考结果。
- 运行时 MatMul 覆盖 FP32、FP16 和静态 INT8 下的矩阵与批量无广播、任一操作数广播、秩不同和批维交错单例广播。
  对齐维度 32 与带尾部的维度 67 覆盖完整块及两个输出维的尾部。每例都在同一执行器上同时改变 A/B 的地址和值。INT8 使用符号相反的非零零点和精确整数参考。
  浮点转置变体与执行器形状变化用例还验证打包方向和无需重建内核的重新派发。

- Attention 通过常规执行器构造基础 MatMul/Softmax 图并要求命中融合。
  FP32/FP16 用例覆盖独立 Dv 的多头布局、带四个非 1 缩放系数的打包拆分与合并、广播加性掩码及两帧不同输入。
  外部闭合的 INT8 QDQ 图沿用共享 FP16 Attention 策略。独立参考实现按文档在各同类型阶段舍入。
  规范化的符号 Attention 图在同一执行器上改变 B/S/Dq/Dv，验证元数据重新派发和输出绑定。
  [调度用例](#default-rank-and-attention)另外检查非整除的序列与通道、预算重绑和共享物理线程时的同步进展。

- LayerNorm 用独立的中心化方差参考验证 FP32/FP16 后缀归一化、可选 beta 及共享的逐张量 INT8 QDQ。
  分解后的归一化链通过统一后缀语义保留末轴及非末轴的单轴归约。一维、轴为零的用例及两个独立的符号前缀维度验证同一执行器处理多种形状的能力。
  启用的优化器用例 `FrontendLayerNorm*` 覆盖导入秩、符号后缀及闭合 QDQ 的几何关系。
  Tile 算子用例覆盖完整后缀归属、字节 ABI、物理步长准入和物化。
- Gather 检查 1/2/4/8 字节数据按位原样存储，覆盖两种有符号索引宽度、多维负索引以及标量和长度为一的向量之间的秩差异。INT64 标量数据还检查规范化的 Slice/Reshape 路径。
- 一元算子的 180 个用例覆盖已有 28 个算子族、Gelu 两种近似模式及三种精度。RSqrt 使用专用的源算子写法。
  Gelu 域元数据对标准域和 Microsoft 域使用相同的参数矩阵和参考实现，覆盖 FP32、FP16 及静态 INT8 QDQ。
  Microsoft 用例使用 erf 形式。所有用例共用同一 TEST_P。
- 二元算子的 138 个用例覆盖 Add/Sub/Mul/Div/Pow/PRelu、三种精度和合法广播，验证操作数顺序以及 PRelu 的方向约束。
- 池化的 240 个用例覆盖 1D/2D/3D 全局平均和最大池化、2D 局部平均和最大池化、三种精度、不同批大小、空间和通道配置及五种局部窗口。
  平均池化显式覆盖计入和排除填充两种情况。共享优化器消除恒等窗口，同时将变化的 INT8 编码保留为显式再量化。
- Cast 的 32 个算子用例覆盖 U8/I32/I64/F32/F16 之间 16 种非恒等转换，验证存储舍入和安全整数窄化。
  二维逐元素产物测试还检查 U8 到 F16 及 I32 到 F16 的扩展符号和选择器。
- QuantizeLinear 与 DequantizeLinear 各 12 个用例，覆盖 F32/F16 到 I8 及反向转换、标量和末轴及中间轴编码、中点舍入、饱和、非零零点，以及允许使用 F32/F16 的缩放系数存储。

一元、二元、Cast 和 Q/DQ 的每组参数均在 `[2,32,67]`（4288 个元素）和 `[4,27,31]`（3348 个元素）上运行。
二元广播形状和 Q/DQ 的逐轴编码从所选基础形状推导，标量与向量操作数各自保留原有广播语义。

`static_int8` 指含常量缩放系数与零点张量的真实源 Q/DQ 图。共享优化器决定能否融合为整数内核，未融合的算子保留显式浮点 Q/DQ 路径。
逐元素基线编码采用零值输出零点，与当前支持的融合模式一致。这不保证每个一元或二元算子族都有融合 INT8 内核，也不保证支持所有编码。
`Precision::DynamicInt8` 使用 INT8 输入和权重存储，操作数带 DQ，输出为无编码的浮点值，既无输出 Q，也不引入运行时缩放系数估计。
`OutputType` 默认为 FP32，现有 Conv 矩阵可显式指定 FP16 输出。`StaticInt8` 保持 INT8 输出。
Conv 统一使用这些精度辅助接口，不再用 `StaticInt8` 叠加私有输出模式表示浮点输出的 INT8。

Conv1D 和 Conv3D 对整数输出及无输出 Q 的图共用已验证的 Conv QDQ 绑定器。不支持的编码保留显式边界。
K1 FP16 DEQUANT 使用 IME1 m8n16k8 矩阵内核，标量路径提供相同组合供参考执行。
已有实数输出 Conv 用例正常验证正确性，不预期因缺少产物而被拒绝。
优化器通过 `MakeSpacemiTTarget(spert::default_backend())` 查询能力以确定特化预期。算子数值测试使用执行器的默认后端。
Conv Direct 回归不按通道数或架构预设一维算法。测试不调用生产特化选择器推导期望值。

公共算子测试辅助函数附上由图持有的 ONNX 初始化器数据，通过提供程序的单后端执行器工厂创建 `kDefaultImpl`，绑定当前图输入并正常编译。
调用方持有的输出存储有边界保护，Predict 期间地址不变。多帧复用执行器和稳定的内部 memref，不依赖调试环境变量、合成区域或分区器。
各算子文件独立定义数值参考和容差，不调用 SPE 内核、`ComputeDispatch` 或生产打包函数。

浮点比较遵循 `abs(actual - expected) <= atol + rtol * abs(expected)`。
FP32 下 Conv 使用 `1e-5/1e-4`，逐元素使用 `2e-5/2e-5`，FP16 下两者都使用 `2e-3/2e-3`。
参考实现先按存储精度解码输入再代入公式。量化 Conv 保留 ONNX 参考语义（先按中点取偶舍入，再加输出零点）。
由于现有 [HP 尾处理约定](../tile_compiler/qdq_representation.md) 在舍入前折入输出零点，允许相差一个量化码值。
量化逐元素算子也允许定点舍入造成一个码值的差异。内核失败会直接暴露，测试不跳过不支持的组合，也不会替换算子图以掩盖数值差异。

归档的 `RealOutput/TileCompilerDynamicConvTest.*` 用例描述输入整数和输出浮点数字节宽度不同的分组 Conv。
旧执行器测试框架只保留源码，这些用例不能作为当前执行证据。

## 执行器迁移后的构建范围

框架目标检查后端选择、插件隔离、图导入和打包 Attention 的融合限制。旧版混合执行器的 TileCompiler 端到端测试和延迟测试源码仍不参与构建。仅构建生产库无法验证数值、模型性能或硬件行为。

未参与构建的 TileCompiler 端到端及基准测试中，EfficientNet 整数参考实现描述未融合的 SE 基线。
重新启用这些目标前需先迁移到内部提升为 FP16 的 SE 约定。该参考实现不能验证当前量化复合融合。
已启用的 `OptimizerSEModule`、`OperatorSEModuleInt8` 和 Default 运行时带行间距的 SE 用例分别覆盖共享融合与准备、独立的内部半精度运算和重新派发时的布局约定。
