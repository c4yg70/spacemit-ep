---
type: Diagnosis
title: K3 上 RVV INT8 填充的零步长加载
description: 升级工具链后卷积边界变慢时，检查标量广播是否生成了零步长向量加载。
tags: [k3, rvv, int8, im2col, gcc, codegen]
sources:
  - id: pad-loop
    resource: "SpacemiT-EP Git 88c2af09dc90a6ffa5ffef7cb62e13b88e5e7098:src/spine_kernel_ext/src/rvv/spe_im2col_2d_nc.cc#L68"
    title: 原始通道填充循环和单列窗口的边界分支
  - id: geometry
    resource: "SpacemiT-EP Git 88c2af09dc90a6ffa5ffef7cb62e13b88e5e7098:test/benchmark/spine_kernel_ext/spe_kernel_ext_rvv_benchmark.cc#L1166-L1167"
    title: 可单独计时的 7×1 与 1×7 INT8 内核
  - id: recovery
    resource: "SpacemiT-EP Git 555f75313880b4e8ce1bd4437702be38643be443:doc/spine_kernel_ext/benchmark.md#rvv-int8-im2col-pad"
    title: K3 Release 微基准和源码修复的指令对照
  - id: models
    resource: "SpacemiT-EP MR !315 (555f75313880b4e8ce1bd4437702be38643be443)"
    title: K3 Default 整模型配对时延和精度验证
generated: {by: "codex/gpt-6", at: "2026-12-21T11:33:07+08:00"}
status: draft
---

# 核心判断

K3 上如果 INT8 卷积只在部分窗口形状下明显变慢，先分开看内部窗口和越界填充。即使源码显式调用了 `__riscv_vmv_v_x_i8m8`，也要在实际加载的核心库里检查热分支。编译器可能把标量广播折叠成从栈上同一地址广播字节的 `vlse8.v`，步长寄存器为 `zero`。[^pad-loop]

# 如何区分

1. 固定源码、构建类型、模型、板卡和线程数，只换工具链。再固定工具链比较提交。分别核对插件和[实际加载的核心库](../debugging/runtime-library-identity.md)。
2. 在本例的 Default 后端，7×1 单列卷积通过 `Im2colVerticalReuse` 复用相邻行。边界或最后一个未配对的输出行进入 `CopyGenericOutput`，越界位置调用 `ZeroChannels<int8_t>`。用 1×7 作为对照，并检查热点是否位于填充值广播。等待屏障的采样占比也可能随慢线程增加。
3. 对 Release 的 `libspacemit_core.so` 执行 `objdump -dC`，查看 RVV 的 `spe_im2col_2d_nc<signed char, 7, 1, 1, 1>`。逐个检查内联的填充分支。同一函数中，某个分支仍有 `vmv.v.x`，另一个分支却可能用了零步长加载。
4. 保持输入和调度不变，对照寄存器广播与零步长加载。用 `rvv/spe_im2col_7x1s1/i8` 和 `rvv/spe_im2col_1x7s1/i8` 分开计时，再回到原模型核对端到端 P50。[^geometry]

# 处理与边界

**定位实验**　在 `88c2af09d` 的 K3 Release 本地对照中，GCC 14.3 生成寄存器广播，GCC 15.2 在一处填充分支生成零步长加载。单独将取地址和零步长加载换成标量加载与 `vmv.v.x` 后，Inception V3 和 Inception ResNet V2 INT8 的延迟恢复。这次汇编替换仅用于诊断，原始采样与汇编文件未入库。

核对两版的实际库时，分别将 `CORE` 指向对应的未剥离符号的核心库，在交叉工具链环境中执行以下命令。保留完整函数，结合采样位置检查各条分支。

```sh
riscv64-unknown-linux-gnu-objdump -dC "$CORE" |
    sed -n '/^[[:xdigit:]]* <.*rvv::spe_im2col_2d_nc<signed char, 7ul, 1ul, 1ul, 1ul>.*>:/,/^$/p'
```

**源码修复**　当整个填充段共用一个标量时，在通道循环外用 VLMAX 初始化一次向量，每轮按实际 VL 存储。GCC 15.2 对修改后的 7×1 热点生成了寄存器广播。[^recovery] 验证时覆盖负填充值、超过 VLMAX 的通道数和末尾短向量。整模型对照使用 Default 后端，每进程计时 10 次，四轮交替先后顺序，分别比较两版 P50。[^models]

填充段很短时，设置 VLMAX 也有成本。其他窗口或其他工具链若没有出现相同热点，应重新测量。填充值变化或需要保留未激活元素时，不能直接复用该向量。

[^pad-loop]: 旧实现每轮按剩余通道数设置 VL，广播和存储写在同一表达式中。
[^geometry]: 两个方向有独立的 RVV 基准入口，固定几何和数据类型即可复测。见[同板微基准](../../spine_kernel_ext/benchmark.md#rvv-int8-im2col-pad)。
[^recovery]: `ZeroChannels<int8_t>` 使用 RVV intrinsic，7×1 单线程内核计时方法和结果见基准记录。
[^models]: MR !315 记录了源码修复在两块 K3 上的独立验证，含两个模型的 1 线程和 8 线程对照。
