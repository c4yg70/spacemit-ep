# 扩展算子基准测试

启用 `SPACEMIT_EP_BUILD_BENCHMARKS=ON` 后构建 Attention 基准程序。

```bash
cmake --build build/x86_64/Release --target spacemit_contrib_attention_perf_test -j
build/x86_64/Release/test/benchmark/contrib_ops/spacemit_contrib_attention_perf_test \
  --benchmark_filter='^attention/' --benchmark_min_time=0.2s \
  --benchmark_out=attention.json --benchmark_out_format=json
```

在 K3 上测试时，交叉构建并部署可执行文件和配套的新 `libspacemit_core.so.2`，将 `LD_LIBRARY_PATH` 指向该库目录。
部署与设备空闲检查见 [build-verify](../../.agents/skills/build-verify/SKILL.md)。
主机结果只能验证功能，硬件性能以 K3 实测为准。计时使用启用优化的 Release 构建。

| 输入 Q/K/V 及输出布局 | 头数 | 每头维度 | 数据类型 |
| --- | ---: | ---: | --- |
| `[1,197,768]` BSH | 12 | 64 | FP32, FP16 |
| `[2,512,256]` BSH | 4 | 64 | FP32, FP16 |
| `[64,49,96]` BSH | 3 | 32 | FP32, FP16 |

每例设置 `q_scale=1/sqrt(head_dimension)` 并转换为张量数据类型，省略 `k_scale`、`v_scale`、`qk_scale` 以使用默认值 `1.0`。
工作线程网格取 1、2、4、8，按后端核心数截断并去重。
用例名包含所有维度、头数、数据类型和工作线程数，例如 `attention/B1_S197_H768_heads12/f16/cores4/manual_time`。
用 `--benchmark_filter='heads12/f16/cores4/'` 选择单个配置，`--benchmark_list_tests=true` 可列出已注册用例，无需创建测试环境。

每个选中配置先将**全部输出元素**与独立的分阶段参考结果比较，包括缩放后的 Q、QK、概率和 PV 按各自数据类型的舍入。输入确定且各处取值不同。
绝对误差上限为 FP32 `2e-4`（考虑现有 RVV Softmax 近似）和 FP16 `0.002`。
非有限结果和未写入的输出均判为失败，程序报告基准错误并以非零状态退出。测试环境和参考结果按需创建，在不同工作线程数及校准过程中复用。未选用例不执行校验。
Prepare 使用注册的最大工作线程网格作为正容量，一整块原始存储中含独立且对齐的外部临时切片，较小网格可复用。
优先采用完整可行的 TCM 计划，TCM 不足时在外部预留内核 `mb` 大小的查询块和完整打包的 K/V。Forward 不分配或释放内存。

这些用例不带注意力掩码。对比改动前后的耗时，可发现 QK 缩放与 Softmax 之间多余的分数遍历。准备阶段得到的掩码数为零时，打包实现必须完全跳过掩码循环。

复用流和准备好的算子上下文。计时排除 Prepare、张量分配、输入生成和正确性检查。每次计时迭代启动完整的 `AttentionForward` 网格并等待完成。
该入口测量独立调度。要验证 [Default 协作计划](../tile_compiler/operator_call.md#default-attention-schedule)，
请使用 [Default 调度用例](README.md#default-rank-and-attention)核对实际执行路径。此基准的耗时不能直接代表协作路径的收益。

- `Time` 和 `kernel_us` 记录最慢工作线程的用时，包含该线程的内部规划、打包、缩放、两次 GEMM 和 Softmax（或选中的标量回退）。测试不强制内核路径，也不改变临时空间预算。
- `launch_us` 记录从 `stream.launch` 到 `future.sync` 的实际耗时，包含线程调度及计时开销。
- `GEMM_GFLOP/s` 按 `4*B*S*S*H / kernel_seconds / 1e9` 计算，分别统计 QK 和 PV 的乘法与加法，不含缩放、Softmax 和打包。
  该指标衡量算法吞吐量，不能用于统计硬件指令数。
- `cores` 表示工作线程网格大小，与 Google Benchmark 主机线程数无关。

原有 `spacemit_contrib_perf_test` 仍包含 YOLO 解码基准。Attention 使用独立入口，避免筛选时触发 YOLO 注册阶段的正确性检查。

<a id="rotaryembedding-lightglue"></a>

## LightGlue 的 RotaryEmbedding

`spacemit_contrib_rotary_embedding_perf_test` 测量 `lightglue_for_superpoint_512_depth9_qkvsplit.fp16.onnx` 使用的扩展整算子。
模型含 18 个签名相同的 RotaryEmbedding 节点。

| 操作数或属性 | 取值 |
| --- | --- |
| X / 输出 | FP16 `[2,512,256]`，连续 BSH 布局 |
| cos_cache / sin_cache | FP16 `[2,512,32]`，连续存储 |
| `num_heads` | 4（每头维度 64） |
| `interleaved` | 1 |
| `rotary_embedding_dim` | 省略，使用完整的头维度 64 |

测试按上述形状和属性构造确定的非均匀输入，运行时无需 ONNX 文件和模型权重。每轮测量一个节点，不对 18 个节点求和。工作线程网格取 1、2、4、8，同时按后端容量和流实际获得的核心数截断并去重。

在所选构建目录中启用 `SPACEMIT_EP_BUILD_BENCHMARKS=ON` 后执行以下命令。

```bash
cmake --build "$BUILD_DIR" --target spacemit_contrib_rotary_embedding_perf_test -j
"$BUILD_DIR/test/benchmark/contrib_ops/spacemit_contrib_rotary_embedding_perf_test" \
  --benchmark_filter='^rotary_embedding/LightGlue/' \
  --benchmark_min_time=0.2s --benchmark_repetitions=5 \
  --benchmark_out=rotary_lightglue.json --benchmark_out_format=json
```

将 `BUILD_DIR` 设为已配置的构建目录。K3 按前述规则部署交叉构建的可执行文件及配套核心库，在板端运行。
用 `--benchmark_filter='^rotary_embedding/LightGlue/.*/cores4/'` 选择模型的四线程配置。
名称包含形状、头数、交错方式、数据类型和工作线程数，例如 `rotary_embedding/LightGlue/B2_S512_H256_heads4_interleaved1/f16/cores4/manual_time`。

每个选中配置先用无效值填充输出，再与独立标量参考逐元素精确比较。参考实现先对 FP16 乘积舍入，再做最终加减。
非有限值、未写入的输出、校验或启动错误均使测试失败并以非零状态退出。校验同时预热已准备的上下文。
测试环境分配、Prepare、输入及参考生成、正确性检查均在计时循环外进行。环境按需创建，列举用例不执行校验。
Prepare 以注册的最大网格作为正的工作线程容量，预留含对齐外部切片的单块存储。共享的五或七平面精确规划器按序列、头和工作线程范围限制行块。
实际 TCM 能容纳完整一行时优先使用，否则使用该线程的外部切片。Forward 不分配或释放内存。

`Time` 和 `kernel_us` 报告完整 `RotaryEmbeddingForward` 调用中最慢工作线程的耗时，包括描述符检查、打包、运算和解包。
`launch_us` 报告启动到同步的实际耗时，含调度和计时开销。`cores` 表示工作线程网格大小，与 Google Benchmark 主机线程数无关。
流、缓冲区和已准备的上下文均复用，不人为限制临时空间或强制选择内核。结果仅反映单节点耗时，不能据此推断整模型加速比。
