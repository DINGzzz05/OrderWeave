# OrderWeave

**[▶ 在线体验 OrderWeave](https://dingzzz05.github.io/OrderWeave/)** · 6 个场景的交互式录制回放，可切换场景、调节倍速、查看执行轨迹和数据变化。

## 存储后端

默认 `OW_STORAGE=sqlite`，保留原有 SQLite 文件与本地方案。设置 `OW_STORAGE=postgres` 后，同一套业务代码改用 PostgreSQL：每个原有数据库文件映射到独立的 `ow_<hash>` schema（保留临时会话隔离），普通表承载业务数据、三表状态和消息日志，`manual_rag` schema 承载版本化的 pgvector 向量索引和父子分块；LangGraph 检查点由 `PostgresSaver` 持久化。Redis 负责手册查询向量的短期缓存；配置 `ORDERWEAVE_TURN_REDIS_URL` 后，同一会话的租约和请求回执也由 Redis 协调。它不保存第二份业务事实。

首次切换：

1. 在 `.env` 设置 `OW_ADMIN_PASSWORD` 和 `OW_PG_DSN`（两者中的密码一致），并设置 `OW_STORAGE=postgres`。
2. 停止旧应用，启动依赖：`docker compose up -d --wait postgres redis`。
3. 初始化扩展、应用角色并迁移旧数据（逐表/逐检查点校验，重复执行不会覆盖新数据）：`uv run python -m core.migrate_storage`。
4. 如启用产品手册检索，先构建索引：`uv run python -m evaluation.harness.techmanualqa index-existing`。`uv run python -m api.start_demo` 在 PostgreSQL 模式下也会自动检查并构建索引。
5. 启动应用：`uv run python -m api.start_demo` 或 `uv run python -m api.web_console`。

`OW_ADMIN_PASSWORD` 只用于初始化，应用运行时只使用 `OW_PG_DSN` 中的 `ow_app`。SQLite 与 PostgreSQL 模式不双写；切回 `OW_STORAGE=sqlite` 即可使用原文件。

## 长期记忆

零售链路的记忆分为四层：本轮上下文是临时视图；短期记忆是会话级状态；长期记忆由语义条目与情景片段组成；所有向量/词法索引都是可重建的派生层。业务库始终是事实源，记忆只提供背景，不能作为身份、确认或授权。

```mermaid
flowchart LR
    A["完成轮次"] -->|"save_turn 同事务"| B[("memory_outbox")]
    B --> C["MemoryWorker"]
    C --> D["MemoryStore"]
    D -->|"quote 校验 / 生命周期"| E[("memory_item + memory_evidence + memory_event")]
    C -->|"轮次派生 / TTL"| F[("memory_episode")]
    E & F -->|"向量 + 词法"| G["派生索引<br/>SQLite 向量 / PG pgvector"]
    G -->|"owner 过滤 · RRF · 重排 · 衰减 · 预算"| H["recall 背景块"]
    H --> I["ContextEngine 本轮上下文"]
```

- **短期记忆**：`conversation_log`、`task_facts`、`request_plan` 等会话级状态保持原样。
- **语义记忆**：`memory_item` 保存偏好、稳定实体和未解决事项；每条必须有 `memory_evidence` 中的用户原话且通过 `quoted()` 校验；支持 add / supersede / retract / expired 生命周期和 owner 级容量上限。模型只从用户原话提出增量，Assistant、工具和模型推断不能成为长期事实。
- **情景记忆**：`memory_episode` 由完成轮次派生，带 TTL（默认 30 天），超龄或超出上限会清理。
- **异步写入**：`save_turn` 在同一事务写 `memory_outbox`（失败用 SAVEPOINT 隔离，不阻断回复）；worker 异步消费、退避重试，超过重试次数后仍保留情景摘录并将队列标记为 `failed`。
- **读取**：`recall` 只返回 owner 匹配且有效的条目；词法与向量召回经 RRF 融合，可选 Qwen 重排、时间衰减、类别配额和字符预算；结果作为不可信背景注入，不参与业务授权。
- **画像**：不再保存 LLM 覆写的单个 JSON；稳定偏好由 active 语义条目的视图生成。`RETAIL_PROFILE_ENABLED` 仅保留给旧 `/chat` 路径。
- **用户遗忘**：`forget` 撤回条目，删除证据与来源轮次的情景片段；完整对话日志按独立的数据保留策略处理。
- **存储**：SQLite 与 PostgreSQL 共用同一套表；PostgreSQL 模式额外使用 `memory_vec_<hash>` 表保存 pgvector 向量。向量模型变更后运行 `reindex`，索引可随时从业务表重建。
- **成本**：开启后每个成功且非确认的轮次会异步增加一次记忆抽取模型调用，计入同一个预算账本；设置 `RETAIL_MEMORY_EXTRACT=false` 可关闭语义抽取，仍保留情景记忆和检索。

长期记忆配置（`.env`）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `RETAIL_ENABLE_MEMORY` | `false` | 是否启用零售长期记忆 |
| `RETAIL_MEMORY_EMBEDDING_MODEL` | 留空=沿用 `RETAIL_EMBEDDING_MODEL` | `qwen` / `minilm` / `none`；留空时 Qwen 不可用会尝试本地 MiniLM，再不可用则只做词法检索 |
| `RETAIL_MEMORY_TTL_DAYS` | `30` | 情景片段 TTL，`0` 表示不过期 |
| `RETAIL_MEMORY_TOP_K` | `8` | 单次 recall 最多注入条数 |
| `RETAIL_MEMORY_BUDGET_CHARS` | `2400` | 记忆背景块字符预算 |
| `RETAIL_MEMORY_EXTRACT` | `true` | 是否调用模型抽取语义记忆 |
| `RETAIL_MEMORY_WORKER` | `true` | 是否启动进程内异步 worker |
| `RETAIL_MEMORY_POLL_SECONDS` | `5` | worker 轮询间隔 |
| `RETAIL_MEMORY_RERANK` | `false` | 是否复用知识检索的 Qwen 重排器 |
| `RETAIL_MEMORY_MAX_ACTIVE` | `80` | 每个 owner 的有效语义条目上限 |
| `RETAIL_MEMORY_MAX_EPISODES` | `300` | 每个 owner 的情景片段上限 |

运维命令（会加载 `.env`；PostgreSQL 模式需设置 `OW_STORAGE=postgres` 与 `OW_PG_DSN`）：

```bash
uv run python -m memory.cli stats --owner <owner>
uv run python -m memory.cli list --owner <owner>
uv run python -m memory.cli forget --owner <owner> --id M...
uv run python -m memory.cli requeue-failed
uv run python -m memory.cli reindex --owner <owner> --embedding qwen
```

`owner` 是 `request_memory_owner(memory_scope, retail_user_id)` 的结果；如果只知道作用域与绑定用户，可改传 `--memory-scope <scope> --retail-user-id <user>`。旧的 `/chat` 路径仍使用 Redis + Chroma 的 `MemoryManager`，不影响零售链路。

## 会话流程

```mermaid
flowchart TD
    A["Web 控制台 · API · 命令行"] --> B["加载会话状态"]
    B --> C{"LangGraph 路由"}
    C -->|新请求| D["单 Agent 或多 Agent 处理"]
    C -->|待确认操作| E["判断用户是否确认操作"]
    D --> F["更新处理结果"]
    E --> F
    F --> G{"还需用户补充或确认？"}
    G -->|是| H["保存检查点并等待回复"]
    H -->|下一条消息| B
    G -->|否| I["返回最终答复"]
```

## 意图识别与角色协作

```mermaid
flowchart TD
    A["用户消息与未完成请求"] --> B["识别意图"]
    B --> C{"选择处理角色"}
    C --> D["综合客服"]
    C --> E["技术支持"]
    C --> F["账单客服"]
    C --> G["转人工处理"]
    D & E & F & G --> H{"需要其他角色接手？"}
    H -->|是| C
    H -->|否| I["汇总各角色的处理结果"]
```

## 上下文与 Agent 执行

```mermaid
flowchart TD
    A["会话历史"] --> D["组装角色上下文"]
    B["任务事实与当前状态"] --> D
    C["跨会话记忆"] -.-> D
    D --> E{"模型输出"}
    E -->|调用工具| F["读取技能说明或调用 MCP 工具"]
    F --> G["将工具结果写入对话记录"]
    G --> E
    E -->|答复草稿| H["核对订单事实与业务事件"]
    H -->|核验通过| I["发送答复"]
    H -->|依据不足| J["修正答复或追问细节"]
```

## 订单与账户操作

```mermaid
flowchart TD
    A["核验用户身份"] --> B{"操作对象"}
    B --> C["待处理订单"]
    B --> D["已送达订单"]
    B --> E["用户账户"]
    C --> F["取消订单或修改商品、收货地址、支付方式"]
    D --> G["退货或换货"]
    E --> H["修改默认地址"]
    F & G & H --> I["校验操作条件并生成待确认详情"]
```

## 二次确认与数据库写入

```mermaid
flowchart TD
    A["展示待确认详情"] --> B{"用户在后续消息中明确确认？"}
    B -->|否| C["不修改业务数据"]
    B -->|是| D["使用相同参数再次调用 MCP 工具"]
    D --> E{"服务端核对已展示详情、数据指纹与一次性凭证"}
    E -->|未通过| F["阻止写入并重新核对状态"]
    E -->|通过| G[("提交业务事务并记录业务事件")]
    G --> H["根据事件返回处理结果"]
```

## 知识库混合检索

```mermaid
flowchart LR
    A["用户问题"] --> B["向量检索（ChromaDB / pgvector）"]
    A --> C["BM25 关键词检索"]
    B & C --> D["RRF 融合"]
    D --> E["Qwen 重排"]
    E --> F["相关知识片段"]
```

## 控制台与回放

```mermaid
flowchart TD
    A["实时会话"] --> B["工作流、模型与工具事件"]
    B --> C["Web 控制台"]
    B -.-> D["JSONL 录制文件"]
    D --> E["按顺序回放事件"]
    E --> C
    C --> F["对话记录"]
    C --> G["数据库变更"]
    C --> H["执行轨迹与费用"]
```

## 离线评测

```mermaid
flowchart TD
    A["评测记录"] --> B{"记录数与计划一致且 ID 唯一？"}
    B -->|否| C["拒绝不完整或重复的记录"]
    B -->|是| D{"评测类型"}
    D --> E["意图识别 Macro F1"]
    D --> F["角色路由准确率"]
    D --> G["恢复场景通过率"]
    D --> H["任务覆盖率与成功率"]
```
