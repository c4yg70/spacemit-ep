---
type: Pitfall
title: 让高秩目标形状的末轴参与验证
description: 扩大秩上限时，用非单例末轴检查形状保真，并另测超限输入的拒绝位置。
tags: [default, reshape, ddim, rank, shape-inference]
sources:
  - id: ddim
    resource: "SpacemiT-EP Git 131befa3c337c4f292a7772dfecaf02926d5b4cc:src/paddle/common/ddim.h#L79"
  - id: admission
    resource: "SpacemiT-EP Git 131befa3c337c4f292a7772dfecaf02926d5b4cc:src/backend/default/spine_default_capability.cc#L639"
  - id: tests
    resource: "SpacemiT-EP Git 131befa3c337c4f292a7772dfecaf02926d5b4cc:test/backend/default/operator/tensor/slice_test.cc#L619"
generated: {by: "codex/gpt-6", at: "2026-12-17T11:30:06Z"}
status: draft
---

# 核心判断

改动张量的最大秩时，分别验证形状容器、算子准入和执行输出。只比较数据字节可能漏掉末轴丢失或交换。
`DDim::kMaxRank` 给出已知秩的表示上限，具体算子还可能要求固定的轴数或布局。[^ddim]

# Examples

用含 6 个 FP16 元素的输入做 Default Reshape。运行时传入一维整数向量，长度为目标秩。
前面的维度设为 1，末两维为 2 和 3。保持元素总数不变，比较完整输出形状、类型和原始字节。
在该版本上逐一覆盖 10 到 16，再用长度 17 的运行时输入验证导入前拒绝。[^tests]

# 如何复用

先找当前容器上限和准入函数，再在实际边界两侧选用例。不要把未知秩、标量和带未知维度的已知秩混在一起。
若失败发生在算子已经进入后端之后，应检查准入和 PIR 导入的约束是否一致。
本例的拒绝条件针对运行时形状输入，不能据此判断常量折叠或其他后端。[^admission]

[^ddim]: DDim 内联存储与访问分派的上限。
[^admission]: SupportsReshape 对运行时形状输入的校验。
[^tests]: PreservesTrailingAxesThroughRank16 和 RejectsRuntimeTargetBeyondRank16BeforeImport。
