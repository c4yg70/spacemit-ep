---
description: 开发或扩展算子、后端能力、接口、工具或其他明确的新行为。
argument-hint: "<新行为、消费者、支持范围>"
---

# 功能开发

按 `.agents/shared/run.md` 选择 `opdev`、`spk`、`tile` 或 `task`。算子示例目录为 `.agents/workspace/opdev-<slug>-<yyyymmdd>/`。需要委派时读取 `.agents/shared/delegation.md`。

1. 从消费者出发，写清触发条件、输出、兼容性、不支持的组合和可见失败行为。确定一条旧版无法满足的正例与一条必须拒绝或保持原路径的反例。
2. 用同族实现查清可复用的接口、数据结构、计算路径、测试和文档。找不到现成实现时说明缺口。核对真实下游消费者，尤其是共享 PIR 和后端差异。
3. 触及边界时读取 `architecture`，新增专化时读取 `specialization`。按 `.agents/shared/risk.md` 确定设计检查点。对可行形态比较复杂度、复用范围、接口代价、回退和验证难度。
4. 选择最少的必要能力。Default 用 `default-operator-dev`，扩展 kernel 用 `kernel-ext-dev`，图编译用 `tile-compiler-dev`。一个相互依赖的接口由一个实现者协调，独立调查或测试可分开。
5. 实现端到端最小可用路径，同步注册、构建和文档。按 `.agents/shared/evidence.md` 检查可见结果、真实命中、拒绝分支和既有调用方。新增 ONNX 支持验证真实 EP 分区，不能拿自动 CPU 执行冒充新增支持。
6. 确认成功条件和风险复核后交付。列出可用条件、未支持项、兼容性、具体测试、文档和未验范围。实现中出现的跨任务经验按需沉淀。

若需求实际是已有能力未按约定工作，沿缺陷修复意图处理。额外扩展需独立判断范围。
