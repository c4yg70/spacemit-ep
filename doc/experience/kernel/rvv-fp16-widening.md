---
type: Optimization
title: RVV FP16 宽加与寄存器复制
description: FP16 输入、FP32 累加的热点有寄存器组复制时，对照显式扩宽与普通加法。
tags: [k3, rvv, fp16, fp32, reduction, widening, register-allocation, efficientnet]
sources:
  - id: nc-change
    resource: "SpacemiT-EP Git 93fd9915644d6c848b39a0c35f5139e749a54dec"
    title: NC FP16 显式扩宽的历史变更
  - id: nc-impl
    resource: "SpacemiT-EP Git 47bdc658c304d61e1c78ffb7b7cc5b0ce61f6368:src/spine_kernel_ext/src/rvv/spe_reduce.cc#L168"
    title: AddNcBlocks 中显式扩宽的实现和目的
generated: {by: "codex/gpt-6", at: "2026-12-17T09:56:33Z"}
status: draft
---

# 核心判断

K3 上处理 FP16 输入并使用 FP32 独立累加器时，若实际热点循环中存在和宽加相关的额外寄存器组复制，可以保持累加顺序不变，只比较宽加和先扩宽再普通加法。显式扩宽可能允许累加器原地更新。[^nc-change]

# 触发信号与机制

EfficientNet B1 FP16 历史调查指向 NC 平均归约。定位时查看实际目标库中的热点循环和寄存器分配，尤其关注 `vfwadd.wv` 周围的 `vmv4r.v`。后续实现保留了显式扩宽方案及其理由。[^nc-impl]

# Examples

保持双链 FP32 求和、输入、布局和调度不变，对照 `vfwadd.wv` 与 `vfwcvt.f.f.v` 加 `vfadd.vv`。先看复制是否减少，再验证输出、通道尾部和实际负载的时延。改变累加链是独立因素，参见 [浮点归约次序与大数消去](./reduction-accumulation-order.md)。

# 何时停止沿用

工具链、LMUL、寄存器压力和硬件变化后先反汇编。目标循环未出现额外复制时，不沿用这条性能解释。CN 末条需要保留未参与计算的部分和，须单独核对。比较前先确认 [实际加载的运行库](../debugging/runtime-library-identity.md)。

历史变更能说明该设计的来源。当前工作负载的收益必须实测。历史实验明细未随本条共享。

[^nc-change]: 旧版 NC 路径改动及保留的 CN 处理。
[^nc-impl]: 在后续版本中可查到该指令选择的代码依据。
