---
type: Guide
title: EP 工程经验库维护指南
description: EP 团队如何提炼、查找、核验和更新工程经验。
tags: [ep, knowledge-management]
generated: {by: "codex/gpt-6", at: "2026-12-17T09:56:33Z"}
status: draft
---

# EP 工程经验库维护指南

本目录是 [Open Knowledge Format v0.2](https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md) 知识包。浏览 [入口](index.md)，新增时复制 [模板](TEMPLATE.md) 的内层内容。接口查询仍使用 EP 的 OpenKernelFormat 索引。

**收录标准**　下一位工程师能据此选对一项实验、识别一个根因、保住一项契约或构造一个反例。适合记录已解决的问题、失败过的具体方法、硬件或工具链行为和复用边界。未解决的需求、日常任务日志和无依据的猜测留在原有工作渠道。

## 如何找

已知领域直接看领域索引。用指令名、数值现象和机制搜索。例如 `git grep -il -e 'widening' -e '寄存器组复制' -- 'doc/experience/*/*.md'` 用于找候选文件。再读条目头信息和反例。模型名提供来源背景，不能代替机制匹配。

## 格式与 EP 约定

- 一个技术判断对应一份 UTF-8 Markdown。路径去掉 `.md` 即 Concept ID，例如 `kernel/rvv-fp16-widening`。选择稳定的机制名。移动会改变 ID，必要时在旧路径保留弃用说明和替代链接。
- `index.md` 和 `log.md` 为保留名，其他 Markdown 都有可解析的 YAML 头与非空 `type`。根索引声明 `okf_version: "0.2"`。领域索引和日志不用头信息。索引按标题分组，每行一个链接和摘要。日志按 `YYYY-MM-DD` 倒序分组。只维护实际存在的目录。
- EP 经验类型使用 Optimization、Pitfall、Diagnosis、Design Pattern。Reference 可存辅助资料。Guide、Template 用于维护。类型和标签是 EP 词表。优先复用标签 `k1`、`k3`、`rvv`、`fp16`、`reduction` 等，按实际适用范围选取。
- 新条目写明 `title`、一句话 `description`、`tags` 和 `status`。使用 `sources` 数组关联固定版本源码、测试、MR 或团队可查的结果。每个来源包含 `resource`。被脚注引用时设置稳定、唯一的来源 `id`。正文脚注标签与它一致。
- 记录 `generated.by` 与 `generated.at`。人用 `human:<id>`，工具和 Agent 用 `<producer>/<version>`，自动流程用 `process:<id>`。日期时间包含时区。没有真实身份和事件时不猜测。
- 数值例子明确环境、计时范围和版本。原始日志不进库。共享经验不能只有被 Git 忽略的本地链接。来源受限时注明限制，未核实的精确收益不作为稳定结论。

同一仓库内的历史来源可以用 `SpacemiT-EP Git <commit>:<path>` 说明范围，定位到行或文档标题时可追加 `#` 锚点。`<commit>` 是完整提交 SHA，`<path>` 是源文件在仓库中的相对路径。先确认本地有对应历史，在仓库根用 `git show <commit>:<path>` 核对正文，锚点只作定位提示。引用整个提交时省略路径。不得写入内部镜像地址或私有日志链接。

## 信任、时效和维护

按 OKF 读取 `verified` 的列表或单个映射。缺失时为未经确认。只有非人工事件时为机器确认，包含 `human:` 确认事件时为人工复核。每次确认记录 `by` 和 `at`。验证者应实际核对正文与来源。格式校验和旧版代码测试无法替代复核知识本身。

v0.2 缺省 `status` 视为 stable。EP 新条目显式使用 draft，经独立核对内容和适用范围后才标为 stable。稳定不保证适用当前代码。实质内容改变时用新生成事件和 draft，旧版确认留在 Git 历史，只在重新核对后追加本版确认。仅补充确认不改生成时间。存在明确时效时用 `stale_after`，到达该时刻先复验，不能据此认定技术判断必错。

| 新证据的含义 | 维护动作 |
|---|---|
| 同一机制、同一结论、相同边界 | 复用原 ID。无新增信息时不改文件 |
| 同一机制出现新硬件、工具链或反例 | 补充条件和依据，必要时收窄原判断 |
| 同一现象有独立根因或独立验证方法 | 另建条目并通过普通 Markdown 链接说明关系 |
| 证据相互冲突 | 核对版本和实验条件，标明争议，降回 draft 待确认 |
| 原建议已失效或已由新机制替代 | 标记 deprecated，保留原因与替代链接，不删除历史 |

现行规范由对应设计文档维护，精确行为由测试约束。经验只解释适用性和工程判断。索引随标题、描述或路径改变而同步，重要新增、修订和弃用追加日志。原始经验来源、生成事件、当前结论三者保持独立。

## 提交前自查

在仓库根运行以下命令，依赖与 `doc/CONTRIBUTING.md` 中的 Agent 检查相同。

```bash
python3 scripts/check_agent_experience.py --format-only
python3 scripts/check_agent_experience.py
```

第一条检查 OKF v0.2 文件结构，允许缺少可选索引和指向暂未撰写的条目。第二条同时核对 EP 维护的索引、摘要、脚注、来源及本地链接。每个领域索引列出直接子目录和本层普通文档各一次。维护链接失效需修正。检查器不会联网确认外部链接、判断经验是否属实或代替独立复核。
