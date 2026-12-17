---
type: Pitfall
title: 浮点归约次序与大数消去
description: 合并累加器或改变展开顺序前，用大数与小增量构造可区分结果的反例。
tags: [fp16, fp32, rvv, reduction, cancellation, accumulation, numerical]
sources:
  - id: nc-test
    resource: "SpacemiT-EP Git 47bdc658c304d61e1c78ffb7b7cc5b0ce61f6368:test/spine_kernel_ext/spe_kernel_ext_reduce_test.cc#L186"
    title: CheckNcPartialSums 与两项归约次序测试
generated: {by: "codex/gpt-6", at: "2026-12-17T09:56:33Z"}
status: draft
---

# 核心判断

FP16 输入已经使用 FP32 累加，改变归约顺序仍可能改变输出。迭代展开、合并独立累加器或替换硬件归约时，要验证既有数值契约。

# Examples

取 `s = 2^-10`，输入 `[65504, s, -65504, s]`，数学和为 `2s`。在 FP32 最近舍入下，顺序求和第一步的增量会被舍去，最终只剩 `s`。分别累加偶数和奇数位置时，大量相消，小量保留，最终是 `2s`。这个反例能暴露只用随机数据可能漏掉的差别。[^nc-test]

# 如何复用

对照候选 sum 和 mean、尾行和带间距的行。现有 `HalfNcRetainsBothFp32PartialSumsAcrossChannelTails` 与 `FloatNcRetainsBothFp32PartialSumsAcrossChannelTails` 提供参考。运行前检查 RVV 构建条件和实际命中数。[^nc-test]

该反例证明顺序会影响结果，不能推出双链在任意输入上都更准确。若只优化 [宽加相关指令](./rvv-fp16-widening.md)，先保持原来的求和顺序。

[^nc-test]: 测试构造了大数消去、通道尾部、行距和受保护的输出边界。
