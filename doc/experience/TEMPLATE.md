---
type: Template
title: EP 经验条目模板
description: 创建一条含来源、边界和反证方法的工程经验。
tags: [ep, template]
generated: {by: "codex/gpt-6", at: "2026-12-17T09:32:57Z"}
status: draft
---

# EP 经验条目模板

复制下方代码块内部到领域目录，以技术机制命名。将尖括号内的内容替换为真实值。只保留适用章节。需要多个来源时用独立脚注标明各自支撑的判断。不要复制模板自身的文件头。

```markdown
---
type: Optimization
title: "<标题，说明发生什么>"
description: "<看到哪个信号时，下一步验证什么>"
tags: [<平台>, <机制>]
sources:
  - id: basis
    resource: "<固定版本链接或可核对的来源>"
    title: "<材料说明>"
generated:
  by: "<实际生成者>"
  at: "<带时区的生成时间>"
status: draft
---

# 核心判断

<说明哪些条件下应做哪项选择，以及原因。>[^basis]

# 触发信号与适用条件

<硬件、工具链、输入特征、布局、运行模式或异常。>

# 机制与处理

<关键因果链，如何排除其他解释，哪个选择解决了问题。>

# Examples

<最小反例或有依据的对照。标明版本、单位与限制。>

# 如何在新任务中验证

<能推翻本判断的最小对照，需保持的语义和不适用条件。>

[^basis]: <来源所支持的结论。>
```

独立核对后才追加 `verified`。存在明确时效才使用 `stale_after`。相关经验通过正文链接，避免复制原文。用 [已收录的反例](kernel/reduction-accumulation-order.md) 查看脚注和反例写法。
