---
type: Diagnosis
title: 插件可能装载错误的核心库
description: A/B 改动未反映到目标进程时，核对插件及其依赖的实际加载身份再重测。
tags: [profiling, runtime, rpath, deployment, shared-library, benchmark]
sources:
  - id: matrix
    resource: "SpacemiT-EP Git 47bdc658c304d61e1c78ffb7b7cc5b0ce61f6368:doc/spine_kernel_ext/benchmark.md#rvv-reduction-matrix"
    title: 同一基准可执行文件下的双库路径核对
generated: {by: "codex/gpt-6", at: "2026-12-17T09:56:33Z"}
status: draft
---

# 核心判断

仅替换部署目录或设置搜索路径，不能证明插件加载了候选核心库。对照实验中先确认真实执行对象，再解释结果。[^matrix]

# Examples

历史 EfficientNet 诊断中曾出现插件经 RPATH 加载原库的情况。该现象来自本地实验记录，本条尚无共享的当次加载日志。仓库内的基准文档能支持核对方法，不能独立证明那次事件的细节。

# 调查办法

用同一可执行文件对照双方。先查候选文件、依赖路径和摘要，再在与正式运行相同的启动条件下核对实际进程映射或装载日志，覆盖运行中动态加载的插件。隔离插桩，确认计时进程身份。哪一侧加载错误，就保留无效原因并重做受影响的完整配对。

若部署内容和实际执行的库均已核实，再查选择路径、计时范围、并发干扰和缓存。相关案例见 [FP16 归约](../kernel/rvv-fp16-widening.md)。

[^matrix]: 基准约定要求核对核心库路径。运行时动态加载还需独立确认。
