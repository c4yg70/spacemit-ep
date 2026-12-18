---
type: Design Pattern
title: 协作网格的空分片也要到达屏障
description: 当任务数超过物理线程数或尾块行数时，核对跨屏障数据的寿命和每个任务的同步次数。
tags: [default, attention, scheduling, workspace, tcm, barrier, tail]
sources:
  - id: dispatch
    resource: "SpacemiT-EP Git 131befa3c337c4f292a7772dfecaf02926d5b4cc:src/backend/default/impl/spine_compute_attention_impl.cc#L98"
  - id: cooperative
    resource: "SpacemiT-EP Git 131befa3c337c4f292a7772dfecaf02926d5b4cc:src/contrib_ops/attention_impl.cc#L846"
  - id: tests
    resource: "SpacemiT-EP Git 131befa3c337c4f292a7772dfecaf02926d5b4cc:test/backend/default/operator/attention/attention_test.cc#L261"
generated: {by: "codex/gpt-6", at: "2026-12-17T11:30:06Z"}
status: draft
---

# 核心判断

只有部分逻辑任务分到输出行时，仍要让整个协作网格按相同顺序到达屏障。多个逻辑任务可能轮流在同一物理线程上执行。
如果一个任务等待时持续独占其他任务为到达屏障所需的暂存资源，整个网格可能无法继续。

# 机制

Default Attention 把跨同步保留的私有 K 分片和共享 V、分数放在外部工作区。各阶段重新取得本核的暂存视图。
QK 阶段按列写分数，全体同步后按行归一化和计算 PV。没有行的任务跳过计算，仍要等其他任务读完，下一轮才能覆盖共享数据。[^cooperative]

# Examples

- 让 3 个逻辑任务处理 145 行。在查询块为 48 行时，末块只剩 1 行。核对另外两个任务仍到达第二次同步。
- 用 1 个物理线程执行含 2 个逻辑任务的网格。检查先到达屏障的任务是否允许另一个任务继续执行。

两个用例都要检查执行完成和参考输出，并给同步测试设置合理超时。[^tests]

# 如何复用

先确认计划选择，再在实际协作函数内部观察各参与者。网格或对齐条件不满足时，即使计划名为
`attention_cooperative`，执行仍可能走独立路径。[^dispatch]
若实际已走协作分支，再按查询块检查两处同步，尤其是零行分片。同步测试只说明相应配置的进展和数值行为，不能证明性能收益。

[^dispatch]: SpineAttentionDispatch 在执行时核对上下文、网格与工作区。
[^cooperative]: Cooperative 中工作区、阶段暂存和两处同步的位置。
[^tests]: OperatorAttentionSchedule 的预算重绑及单物理线程用例。
