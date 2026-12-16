# MLIR 图后端

`SpineMlirGraphExecutor` 直接继承 `framework::SpineGraphExecutor`，持有完整的语义图 `SpineGraph`、已加载的 JIT 模块和后端运行时资源。
其构造函数接收图所有权句柄、`framework::SpineExecutorOptions` 和用于 EPC 导出的 `SpineMlirExecutorOptions`。
执行器从所持有的图中直接借用初始化器的字节数据，各图副本共享这些不可变数据。

JIT 模式下，前端依次绑定图输入、调用 `Compile()` 推导输出、绑定输出缓冲区，再调用 `Predict()`。编译推迟到运行时输入元数据就绪后进行。
纯形状推导只更新语义张量元数据，不构造可执行算子。输入签名或推导出的中间值、输出形状发生变化时，重建静态 JIT 模块。边界参数顺序与执行器的输入输出顺序一致。

`SpineMlirBuilder::BuildModule()` 直接写入 `ConstantIndexMap`。
常量通过 `tensor_ext.assume_const` 物化，每个已加载的模块只从不可变初始化器数据绑定一次常量。
各节点已注册的 lowering 实现与构建器位于同一目录，通过 `MlirNodeAttributes` 读取语义属性。

当索引是不可变的 INT32 或 INT64 标量时，Gather 按所选轴的长度归一化负索引，生成静态降秩切片，再原样复制结果。
Sigmoid 生成 Logistic 函数。
Gelu 在 `approximate` 缺省或为 `"none"` 时生成 `0.5 * x * (1 + erf(x / sqrt(2)))`，为 `"tanh"` 时采用 ONNX 的 tanh 近似。
两者都将 FP16 输入扩展至 FP32，仅在输出时舍入一次。
具名的逐通道 Conv 携带中端读取的 `spine_implementation = "depthwise"` 标记。
MatMul 使用共享的二维权重时，所有批大小（含 1）都采用全秩通用张量收缩。仅用作 Div 除数的不可变标量按单元素张量绑定，便于中端融合广播。
图输出以及被其他操作数共用的初始化器保留 ONNX 原始秩。

每次推理为选定的后端获取一个 `spert::Stream`。
现有 `SpineMlirRuntimeContext` ABI 将 `stream.raw()`（`StreamState*`）和线程数传给生成代码，生成的入口在返回前等待流上所有任务完成。
分配句柄指向 `SpineMlirRuntimeResources`，其中的 `SpineCompiledMemory` 持有从 SpeRT 申请并按 ID 缓存的内存。
EP 保留 `spine_alloc_with_id` 和 `spine_free_with_id` 管理其生命周期。先卸载模块，再释放缓存。
SpeRT 提供 `spine_malloc` 和 `spine_free`。
`spine_malloc` 返回的对齐存储不保证初值，使用者必须在读取前初始化相应字节。

构建 `src/backend/mlir/` 后端须启用 `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON`，提供 `thirdparty/spine-mlir` 源码，并用 `SPINE_MLIR_LLVM_DIR` 选择匹配的 LLVM/MLIR SDK。
外部构建的 spine-mlir 可通过 `SPINE_MLIR_EXTERNAL_BUILD` 接入。
目标名仍为 `spine_mlir_impl`，`spine_link_mlir()` 提供最终共享库所需的 MLIR 依赖。

JIT 工具和流水线沿用 `spine_mlir_env.h` 中的 `SPACEMIT_EP_MLIR_*` 环境选项。
产物优先写入 `SPACEMIT_EP_MLIR_CACHE_DIR`，未设置时写入运行时文件系统临时目录下的 `spacemit_ep_mlir_modules`。
每次重建都使用独立的模块符号和产物文件名。

`epc_cli --backend spine_mlir` 将一张静态图导出为独立的 EPC 部署包。
ORT Compile 回调根据声明的端口元数据和不可变初始化器推导形状。
可覆盖默认值的运行时端口只提供声明的类型和形状，因此依赖其实际取值的 Reshape 会在编译时失败。
常量槽按 `ConstantIndexMap` 的顺序排入同一块内存，偏移满足对齐要求，空隙补零。编译器在创建会话时导出这块内存及设备端 DSO。
设备运行时在 ForwardPrepare 中通过 `bind_const` 绑定原始常量。首次 Forward 仍可能执行 MLIR 内部的权重打包。

需提供主机版 `spine-graph-opt`、`mlir-translate`、`llc` 以及 RISC-V C++ 工具链。
`llc` 直接生成 RISC-V 目标文件。C++ 工具链编译 EPC 适配层，再与该目标文件和目标平台的核心库链接。
安装包将文本工具放在 `tools/spine_mlir/bin` 下，后端以自身库所在位置为基准查找。
可通过 `PATH` 和环境变量 `SPACEMIT_EP_MLIR_GRAPH_OPT`、`SPACEMIT_EP_MLIR_TRANSLATE`、`SPACEMIT_EP_MLIR_LLC` 覆盖查找结果。
MLIR 和 TileCompiler 共用 `SPACEMIT_EPC_DEVICE_CXX` 提供程序选项来指定设备端 C++ 编译器，未设置时读取同名环境变量。
可用 `SPACEMIT_EPC_DEVICE_MARCH` 覆盖目标 ISA，默认值为 `rv64gcv`。
K3 EPC 导出采用基础流水线时，如果所选 `spine-graph-opt` 支持精确的 FP16 GELU 查找表，编译器会在模型初始化时建表，供符合条件的 GELU 算子共享。
旧版编译器直接计算相同的 erf 公式。
通过 `SPACEMIT_EPC_DEVICE_CCPKG_DIR` 提供程序选项（由 `--options` 传入）选择包含 RISC-V 核心库和配套 MLIR ABI 头文件的工具包，其优先级高于环境变量和相对安装路径。
