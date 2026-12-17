# 运行目录、决策和交付

## 启动

简单查询可直接答复，无需创建目录。需要跨阶段证据的任务使用 `.agents/workspace/<prefix>-<slug>-<yyyymmdd>/`。采用本地开始日期，slug 用小写英文、数字和连字符。同日重名给 slug 追加序号，再单独记录前次运行位置。继续同一运行前核对其负责人和真实工作树。

依次按主目标选目录。独立评审运行关联父运行，串行阶段可以共用父运行已核实的资料。

| 任务范围 | 目录 |
|---|---|
| 性能 | `.agents/workspace/perf-<slug>-<yyyymmdd>/` |
| 独立边界评审 | `.agents/workspace/review-<slug>-<yyyymmdd>/` |
| 独立 Tile 架构审查 | `.agents/workspace/tc-review-<slug>-<yyyymmdd>/` |
| 算子开发 | `.agents/workspace/opdev-<slug>-<yyyymmdd>/` |
| 编译器开发 | `.agents/workspace/tile-<slug>-<yyyymmdd>/` |
| 扩展 kernel 开发 | `.agents/workspace/spk-<slug>-<yyyymmdd>/` |
| 其他结构化任务，启动时写 `task.md` 作为受管目录标记 | `.agents/workspace/task-<slug>-<yyyymmdd>/` |

## 按需保存

| 位置 | 编写者 | 内容 |
|---|---|---|
| `task.md` | 主 Agent | 原始目标、约束、参考版本、验收、测量协议、当前阶段及停止条件 |
| `scout.md` | 侦察者或主 Agent | 调用链、证据、已知约束、未解释部分 |
| `design.md` | 设计者 | 候选方案、代价、适用条件、风险、需要的决策、批准范围和反例 |
| `impl.md` | 实现者 | 行为变化、文件、注册、测试、文档、候选身份 |
| `arch-review.md` | 独立领域专家 | 设计结论、触发等级、批准范围、实现一致性及复核结果 |
| `review.md` | QA 或独立评审者 | 版本、验证状态、意见及旧意见核销 |
| `experiments.tsv` | 实验负责人 | 每个假设一次决定，保留失败和无效测量 |
| `evidence/` | 执行者 | 原始结果、命令、输入和产物身份 |
| `evidence/index.tsv` | 执行者 | 复杂实验按结论定位原始证据 |
| `handoff.md` | 主 Agent | 交付摘要，阻塞或暂停时说明恢复动作 |

简单变更可在实现记录中内联必要证据。复杂任务按需保存。每项有运行目录的工作以交接摘要结束。阶段间复用已经记录的位置，避免复制整份报告。多轮评审在文件内用版本标题追加，保留旧判断的适用范围。

### 记录格式

下列字段以 Tab 分隔，单元格内换行和 Tab 转义。路径相对本次运行目录，较长输出存文件。每个快照标识可在 `task.md` 或证据清单中解析至完整身份。证据 ID 在一次运行内唯一。

```text
experiments.tsv
round	hypothesis	change	base	candidate	metric	before	after	delta	checks	decision	evidence	note

evidence/index.tsv
id	claim	kind	snapshot	environment	method	expected	actual	status	artifact	limits
```

例如，某轮确认插件仍加载基线库时，保留错误绑定记录，将该轮标为 INCONCLUSIVE，注明从正式统计排除的依据。修正后重新完整采集受影响对照，不能只替换表现差的一侧。

## 暂停、恢复与失败

- 在阶段边界记录已完成、证据摘要、正在运行的作业、未提交内容、设备使用、未决条件和下一项动作。暂停不强制制造 WIP 提交。
- 恢复时读 `task.md`、最新交接和相关实验行，再查分支、工作区、子模块和产物。按 [证据协议](evidence.md) 判断有效性，只补受影响项。用户追加约束改变方案时记录失效范围。
- 同一根因同一前提下的修复连续两次失败，停止重复补丁，直接验证共同前提。没有新证据或替代路径时交接。具有新证据的独立性能假设按目标与预算推进，不能把反复重试改名为新实验。
- 不完整的接口、stride 或 ABI 回查声明、调用点、注册与 scalar。确认无匹配实现时记录缺口，只有已支持的 fallback 可以作为回退。
- 交付写清原目标、最终版本、有效证据、未验项、技术选择、文档与决定。按 [风险协议](risk.md) 选择报告、本地提交或交接。提交前若 hook 改动被测行为，补做相应验证。

## 留存

工作区和历史目录均忽略。合入相关证据按贡献指南写进 MR。长期知识进入项目经验库，正式测量成果按对应 benchmark 规范保存。用户要求清理时按 `workspace-cleanup` 预览、核对活跃任务和未提交恢复材料，重要资料先归档到 `.agents/history/`，再在获准范围内清理。`scripts/clean_agent_workspace.sh` 默认预览，默认天数 14，保留参数 3。仅有 `task.md` 的通用任务目录才进入候选，已有的其他前缀保持兼容。脚本会处理已注册的工作树，应用前必须复核预览和归档。禁止向仓库提交临时材料。
