# sapience Turn Loop MVP 继续设计

这份文档承接外部的 MVP 说明，目标不是重新定义产品，而是把它收敛成一份贴合当前 `sapience` workspace 的下一阶段设计。

当前代码已经有 crate 分层和最小 CLI 闭环，但还停留在 bootstrap 状态：

- `sapience-protocol` 只有极少数 turn 事件
- `sapience-model` 还是 echo client
- `sapience-tools` 只有 trait 和 registry，还没有真实工具
- `sapience-runtime` 还没有真正的 tool loop
- `sapience-cli` 只是把事件打印到标准输出

下一阶段的目标不是“做大”，而是把它推进到一个真正成立的单 agent、单 workspace、可观察、可恢复的 coding agent MVP。

## 1. 产品边界

这一版继续坚持下面的边界：

- 单 session
- 单 agent
- 单 workspace
- 单线程 turn loop
- CLI 优先
- 工具静态注册

这一版明确不做：

- 多 agent 编排
- 长期 memory
- 通用插件市场
- 浏览器 GUI
- 开放式命令执行

## 2. 当前架构缺口

现在最重要的缺口不是“模型还没接真 provider”，而是 runtime 还没有稳定的回路对象模型。

当前实现更像：

```text
CLI -> Runtime -> EchoModel -> TurnEvent
```

目标应该收敛到：

```text
CLI
  -> SessionManager
    -> Session
      -> ActiveTurn
        -> ContextManager
        -> ModelClient
        -> ToolRegistry
        -> AuditLog
```

其中最关键的是 `ActiveTurn`，因为它负责驱动真正的闭环：

```text
UserInput
  -> build prompt
  -> call model
  -> receive model event
  -> detect tool request
  -> authorize tool
  -> invoke tool
  -> append tool result
  -> continue model loop
  -> complete turn
```

## 3. 建议的 crate 责任

当前 crate 划分方向是对的，下一步重点是把边界做实。

### `sapience-protocol`

保留“共享协议层”的定位，只放稳定的跨 crate 类型：

- `SessionId`
- `TurnId`
- `UserInput`
- `Message`
- `ToolCall`
- `ToolResultEnvelope`
- `TurnEvent`
- `ApprovalRequest`
- `ApprovalDecision`

这里不要放：

- provider SDK 细节
- 文件系统实现
- CLI 展示逻辑

### `sapience-model`

负责统一模型适配层，而不是承担 runtime 状态。

建议拆出以下对象：

- `ModelRequest`
- `ModelMessage`
- `ModelToolSpec`
- `ModelEvent`
- `ModelClient`

`ModelEvent` 下一版不要只保留文本 delta，至少要覆盖：

- `MessageDelta`
- `ToolCallRequested`
- `Completed`
- `Failed`

这样 runtime 才能真正监听模型请求工具，而不是把工具调度逻辑塞进 CLI。

### `sapience-tools`

继续保留静态注册模型，但把结果结构化。

建议新增或扩展：

- `ToolSpec`
- `ToolSchema`
- `ToolContext`
- `ToolResult`
- `Artifact`
- `ToolErrorKind`
- `ToolRegistry`

`ToolResult` 建议升级为：

```rust
pub struct ToolResult {
    pub success: bool,
    pub output_text: String,
    pub artifacts: Vec<Artifact>,
    pub metadata: serde_json::Value,
}
```

第一版工具集合建议严格限制为：

- `list_files`
- `read_file`
- `search_text`
- `write_file`
- `exec_command`

其中实现顺序必须是只读优先，写入第二，命令执行最后。

### `sapience-runtime`

这里应该变成真正的系统核心。

建议先引入四个对象：

- `SessionManager`
- `Session`
- `ActiveTurn`
- `ContextManager`

职责建议如下：

- `SessionManager`：创建、加载、列出 session
- `Session`：保存会话消息和元数据，发起新 turn
- `ActiveTurn`：驱动一次模型和工具闭环
- `ContextManager`：从系统提示、项目指令、消息历史、工具结果中挑选本 turn 上下文

### `sapience-cli`

CLI 第一版不追求复杂交互，只做三件事：

- 接收用户输入
- 消费事件流
- 在需要时响应审批

CLI 不应该直接知道 runtime 内部状态细节，它只消费 `TurnEvent`。

## 4. 运行时对象模型

下一版建议把运行时对象收敛为下面这个最小集：

```text
App
  -> SessionManager
  -> RuntimeConfig

SessionManager
  -> Session

Session
  -> session_id
  -> transcript
  -> workspace_root
  -> run_turn()

ActiveTurn
  -> turn_id
  -> context
  -> model_client
  -> tool_registry
  -> cancellation_token
  -> event_sender
```

关键点：

- `Runtime` 可以保留为门面对象，但真正执行逻辑应该下沉到 `Session` 和 `ActiveTurn`
- 不要让 CLI 组装 prompt
- 不要让模型层感知文件系统
- 不要让工具层直接读写 session 状态

## 5. 事件模型

当前 `TurnEvent` 太薄，下一版应该把“可观察”真正做出来。

建议事件先扩到以下集合：

- `TurnStarted`
- `PromptBuilt`
- `MessageDelta`
- `ToolCallRequested`
- `ToolCallApproved`
- `ToolCallRejected`
- `ToolCallStarted`
- `ToolCallFinished`
- `FileWritten`
- `TurnCompleted`
- `TurnFailed`

建议原则：

- event 面向事实，不面向 UI 样式
- event 应该足够支持日志回放
- event 需要携带稳定 id，方便 CLI/TUI 以后定位同一次 tool call

当前 workspace 已经开始落地这一层：

- `TurnStarted`
- `PromptBuilt`
- `MessageDelta`
- `ToolCallRequested`
- `ToolCallStarted`
- `ToolCallFinished`
- `TurnCompleted`
- `TurnFailed`

其中 `PromptBuilt` 当前会在每次 model request 之前发出一次，而不是只在 turn 开头发一次。这样一轮 turn 内只要发生了 tool 回流，新的 prompt 组装也能被观察到。

一个典型事件流应该像这样：

```text
TurnStarted
PromptBuilt
MessageDelta
ToolCallRequested(read_file)
ToolCallStarted(read_file)
ToolCallFinished(read_file)
MessageDelta
ToolCallRequested(write_file)
ToolCallStarted(write_file)
FileWritten
ToolCallFinished(write_file)
TurnCompleted
```

## 6. 上下文管理

这一版先做 `context manager`，不做长期 memory。

建议本 turn 上下文组成固定为：

```text
system prompt
+ AGENTS.md / 项目指令
+ recent conversation
+ selected tool outputs
+ current user input
```

这里最值得先做的是“选择逻辑”，而不是“压缩历史”。

建议 `ContextManager` 对外暴露一个单一接口：

```rust
pub trait ContextManager {
    fn build_prompt(&self, session: &Session, input: &UserInput) -> PromptBundle;
}
```

这样以后无论是换 provider，还是增加摘要步骤，都不会把逻辑散落到 runtime 和 CLI 两边。

当前 MVP 的最小落地可以先收敛为：

- `DefaultContextManager` 固定读取 workspace root 下的 `AGENTS.md`
- 将 `AGENTS.md` 内容并入 system prompt
- 将 recent conversation、assistant 中途解释文本、tool results 统一纳入下一次 prompt 组装
- 先不做历史压缩，只做明确、稳定、可观察的选择逻辑

## 7. 工具与安全边界

第一版的产品差异点之一就是“受控执行”，所以安全边界不是补丁，而是主设计。

### workspace 边界

所有文件工具都必须：

- 只接受相对路径或经过规范化的路径
- 拒绝越过 `workspace_root`
- 在事件中记录规范化后的目标路径

### 只读和变更分层

工具应按风险分层：

- 只读：`list_files`、`read_file`、`search_text`
- 变更：`write_file`
- 高风险：`exec_command`

### `write_file`

第一版先不要做复杂 patch 语义，可以先做整文件写入，但要补齐：

- 目标路径校验
- 写入前事件
- 写入后事件
- 审计记录

### `exec_command`

命令执行不要默认开放。

第一版建议限制为：

- 仅允许 workspace 内执行
- 默认无网络
- 仅允许白名单命令
- 必须有超时
- 必须有输出截断
- 默认要求审批

如果没有这些限制，runtime 很快会被异常处理和安全问题拖住。

## 8. 持久化与恢复

原始文档把“可恢复”列为 MVP 能力，这一点值得尽早设计，但实现可以分阶段。

建议分两层：

- transcript：JSONL
- session metadata：先用 JSON 文件，后续再升级 SQLite

第一版不一定要立刻新增 `sapience-storage` crate，但接口应该先想清楚。

建议抽象出：

- `SessionStore`
- `TranscriptStore`

当恢复能力真正开始实现时，再决定是否把它单独拆成 `sapience-storage`。

## 9. 建议的模块落点

如果保持当前 crate 数量不变，下一步模块可以先这样放：

### `sapience-protocol/src/lib.rs`

短期内可以拆成：

- `session.rs`
- `message.rs`
- `tool.rs`
- `event.rs`

### `sapience-model/src/lib.rs`

短期内可以拆成：

- `client.rs`
- `request.rs`
- `event.rs`
- `echo.rs`

### `sapience-tools/src/lib.rs`

短期内可以拆成：

- `registry.rs`
- `types.rs`
- `list_files.rs`
- `read_file.rs`
- `search_text.rs`
- `write_file.rs`
- `exec_command.rs`

### `sapience-runtime/src/lib.rs`

短期内可以拆成：

- `runtime.rs`
- `session.rs`
- `turn.rs`
- `context.rs`
- `audit.rs`

### `sapience-cli/src/main.rs`

先保持轻量，后面如果交互增加，再拆：

- `render.rs`
- `approval.rs`

## 10. 推荐的迭代顺序

按照当前 repo 状态，建议我们不要同时推进所有方向，而是分四步。

### 阶段 A：把协议做厚

目标：

- 扩展 `TurnEvent`
- 引入 `TurnId`
- 引入结构化 `ToolCall` 和 `ToolResult`

完成标准：

- 事件类型足够表达未来 tool loop
- CLI 仍然能编译运行

### 阶段 B：把 runtime 做成真正的 turn loop 外壳

目标：

- 把 `run_turn` 从“一次性拿完模型结果”改成“消费模型事件”
- 加入 `ActiveTurn`
- 让 runtime 有能力处理中途 tool request

完成标准：

- 即便模型还是 echo client，runtime 结构也已经为工具回流留好了位置

### 阶段 C：接入只读工具

目标：

- 实现 `list_files`
- 实现 `read_file`
- 实现 `search_text`

完成标准：

- runtime 能执行真实工具
- 事件流里能看到工具调用全过程

### 阶段 D：接入写入和受限命令

目标：

- 实现 `write_file`
- 最后实现 `exec_command`

完成标准：

- 形成真正的 coding agent MVP
- 对高风险操作具备最小审批和审计

## 11. 下一批接口优先级

如果我们下一轮就开始写代码，最值得优先敲定的是这几组接口：

1. `sapience_protocol::TurnEvent`
2. `sapience_protocol::ToolCall`
3. `sapience_tools::ToolResult`
4. `sapience_model::ModelEvent`
5. `sapience_runtime::ActiveTurn`

原因很简单：

- 这些接口一旦稳定，后面的工具实现和 CLI 展示都能持续往前推
- 如果这些接口没定住，后面每加一个工具都会反复返工

## 12. 一句话判断

对当前 `sapience` 来说，下一阶段最正确的方向不是继续抽象“agent graph”，而是把现有 bootstrap 推进成一个有真实事件流、有工具边界、有安全约束的 `turn loop runtime`。
