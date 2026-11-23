# 任务委派

所有工作流提示共用本说明。`AGENTS.md` 的代理工作流章节规定各角色的职责，
本文件规定如何启动子代理。

## 通用委派接口

项目在 dsh、Claude Code 和 Codex 中使用同一套委派接口，工作流可以共用：

```
delegate_to_agent(agent_type, task, working_dir) -> task_id
get_delegation_status([task_id, ...], wait_ms)   # 收集结果。wait_ms=0 表示一直等待
```

一次用 `get_delegation_status` 查询多个任务时，接口会并行检查。任一任务结束或需要人工介入时即可返回。
`agent_type` 指定子代理的运行时，例如 `codex` 或 `claude_code`。

各运行时还可以用原生工具启动同类子代理或发起后续任务：

| 运行时 | 原生委派工具 |
|---|---|
| dsh | 使用上述通用接口 |
| Claude Code | `Agent`（子代理类型为 `claude`、`Explore`、`general-purpose`、`Plan` 等），以及 `SendMessage`、`ListAgents`、`TaskStop` |
| Codex | `collaboration.spawn_agent`，以及 `followup_task`、`wait_agent`、`list_agents`、`send_message`、`interrupt_agent` |

## 传递角色说明与上下文

运行时不会自动将 `.agents/agents/*.md` 注册为子代理定义。编排者读取
`.agents/agents/<name>.md`，把角色全文、具体任务和仓库上下文一并放进 `task`。

- 子代理启动时没有本次会话、前序消息和已打开文件。把任务所需的信息都放入 `task`。
- 角色文件的 `tools:` 字段用于说明工具范围，不能限制实际权限。委派只读任务时明确写出
  「只读，不得修改任何文件」。在 Claude Code 中选用 `Explore` 类型。
- 权限请求、沙箱拒绝或计划确认都可能使子代理停下来等待人工处理。无人值守的流程让子代理负责
  只读侦察和验证。需要额外权限的步骤交由与用户直接交流的编排者执行。

子代理继承当前模型。不要指定其他模型。委派不可用时在本地完成工作，并按规则 12
说明哪些检查改由本地执行。

## 验证角色独立于实现

由 `qa-inspector` 和 `tile-compiler-architect` 独立判断实现是否符合要求。
将实现与验证拆成单独的委派任务，以保留独立复核。
