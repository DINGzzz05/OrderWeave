# OrderWeave

**[▶ 在线体验 OrderWeave](https://dingzzz05.github.io/OrderWeave/)** · 6 个场景的交互式录制回放，可切换场景、调节倍速、查看执行轨迹和数据变化。

OrderWeave 是一个零售售后客服项目。用户可以查询订单、查阅产品手册，或在核对操作详情后提交退换货。控制台可以追踪每轮对话调用了哪些工具、修改了哪些数据，以及最终回复依据了哪些业务事件。

| 模块 | 实现 |
|---|---|
| 服务与编排 | FastAPI、LangGraph、ReAct 工具循环、stdio MCP |
| 持久化 | PostgreSQL、pgvector、Redis，也支持 SQLite 本地模式 |
| 检索 | BM25、向量召回、RRF、Qwen 重排、父子分块 |
| 控制台 | React、TypeScript、Vite、SSE、SVG、JSONL 回放 |

## 本地运行

只看录制轨迹可以直接打开上方在线体验。运行实时会话需要 Python 3.12、uv、Node.js 和兼容 Anthropic Messages 的模型服务。以下命令在项目根目录执行。

```powershell
uv sync
# 保留已有的本地配置
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 配置 `ANTHROPIC_API_KEY`、`LLM_MODEL`，按需设置 `ANTHROPIC_BASE_URL`。核对 `RETAIL_SEED_PATH` 和 `RETAIL_POLICY_PATH` 指向本地零售数据及政策文件。首次运行可以先关闭长期记忆并留空手册路径，待基础会话可用后再启用检索。

## 存储后端

默认 `OW_STORAGE=sqlite`，保留原有 SQLite 文件与本地方案。设置 `OW_STORAGE=postgres` 后，同一套业务代码改用 PostgreSQL：每个原有数据库文件映射到独立的 `ow_<hash>` schema（保留临时会话隔离），普通表承载业务数据、三表状态和消息日志，`manual_rag` schema 承载版本化的 pgvector 向量索引和父子分块；LangGraph 检查点由 `PostgresSaver` 持久化。Redis 负责手册查询向量的短期缓存；配置 `ORDERWEAVE_TURN_REDIS_URL` 后，同一会话的租约和请求回执也由 Redis 协调。它不保存第二份业务事实。

首次切换：

1. 在 `.env` 设置 `OW_ADMIN_PASSWORD` 和 `OW_PG_DSN`（前者是数据库管理员密码，后者包含应用账号 `ow_app` 的密码，建议分别设置），并设置 `OW_STORAGE=postgres`。
2. 停止旧应用，启动依赖：`docker compose up -d --wait postgres redis`。
3. 初始化扩展、应用角色并迁移旧数据（逐表/逐检查点校验，重复执行不会覆盖新数据）：`uv run python -m core.migrate_storage`。
4. 如启用产品手册检索，先构建索引：`uv run python -m evaluation.harness.techmanualqa index-existing`。`uv run python -m api.start_demo` 在 PostgreSQL 模式下也会自动检查并构建索引。
5. 启动应用：`uv run python -m api.start_demo` 或 `uv run python -m api.web_console`。

`OW_ADMIN_PASSWORD` 只用于初始化，应用运行时只使用 `OW_PG_DSN` 中的 `ow_app`。SQLite 与 PostgreSQL 模式不双写；切回 `OW_STORAGE=sqlite` 会读取原文件，切换后新增的 PostgreSQL 数据不会自动同步回去。

## 三层记忆

| 层次 | 回答的问题 | 存储与读取方式 |
|---|---|---|
| 工作记忆 | 本次会话刚才说了什么？ | `conversation_log` 按轮次和序号记录消息与工具往返，`context_state` 保存压缩边界和摘要。历史预算默认 32,000 tokens，超出后先省略早期快照和大段工具结果，仍超预算再尝试摘要。原日志保留。 |
| 业务记忆 | 用户要办什么，授权了什么，实际办到了哪一步？ | `request_plan` 记录需求和进度，`pending_actions` 保存操作参数及数据指纹，`confirmation_decisions` 按轮次和操作 ID 记录授权，`retail_events` 记录执行事实。 |
| 长期记忆 | 用户有哪些稳定偏好，过去遇到过什么问题？ | `memory_item` 保存偏好、实体和持续问题，`memory_episode` 保存单轮对话摘录。召回结果只作为背景，不能代替身份核验或操作授权。 |

### 跨会话跟单

身份绑定后，服务将私有记忆范围和业务用户 ID 组合为 `owner`。消息含订单号或“上次”“进度”等追问词时，`prepare_state` 查询其他会话的相关请求。业务 Agent 也可以通过 `search_user_requests` 主动查询。涉及退款、发货等实时状态时，仍需核对订单和业务事件。

- 同库直查优化在本地工作区实现。按 `request_plan(owner, updated_at)` 查询，并核对会话身份与订单归属。尚未包含该优化的版本通过 `request_plan_index` 查询。
- 独立会话库需要显式配置共享目录。Web 控制台开启录制时会配置共享请求索引。相同的 owner 不会自动打通隔离的长期记忆表。

### 长期记忆如何写入

```mermaid
flowchart TD
    A["回复完成并通过业务校验"] --> B["save_turn 保存对话及消息日志"]
    B --> C{"已启用记忆、有 owner、处理成功且非按钮确认？"}
    C -->|是| D["同一事务写入 memory_outbox"]
    C -->|否| E["提交会话数据"]
    D --> E
    E --> F["结束本轮请求"]
    E -->|已入队| G["asyncio.Event 唤醒 Worker"]
    H["定时轮询，默认 5 秒"] --> I["领取待处理任务"]
    G --> I
    I --> J["保存用户原话和最终回复摘录"]
    I -->|值得抽取| K["模型提出新增、替代或撤回建议"]
    K --> L["核验用户原话及目标记录"]
    J --> M["持久化记忆并更新向量与任务状态"]
    L --> M
```

`asyncio.create_task` 启动进程内 Worker。通知只负责唤醒，数据库保存待处理任务。入队失败由保存点隔离，后台抽取遇到可重试错误时退避重试。只有通过筛选的消息才会触发语义抽取模型调用，费用计入预算账本。

- **语义条目**分为 `preference`、`entity` 和 `issue`。模型只能引用用户原话，后端校验后写入条目、证据和变更事件。旧条目可被替代或撤回。
- **情景片段**取自用户原话和最终回复，各最多截取 1,200 字符，默认保留 30 天。它与当前会话的压缩摘要独立生成。
- **画像**复用有效、非敏感的偏好和实体，最多取 3 条。零售长期记忆有独立的画像筛选逻辑，不能仅凭旧配置 `RETAIL_PROFILE_ENABLED` 判断是否注入。

### 长期记忆如何召回

```mermaid
flowchart LR
    A["用户原话 + owner"] --> B["有效条目与其他会话的情景片段"]
    B --> C["BM25"]
    B --> D["向量检索"]
    C --> E["RRF 融合"]
    D --> E
    E --> F["可选重排、时间衰减、类型加权"]
    A --> G["稳定画像"]
    G --> H["按 ID 去重并控制预算"]
    F --> H
    H --> I["注入本轮角色上下文"]
```

语义条目和情景片段的排序半衰期分别为 120 天和 30 天，类型权重分别为 1 和 0.75。动态召回最多取 4 条语义记忆、2 条情景记忆，与画像共享 8 条、2,400 字符的总预算。向量不可用时可使用词法召回。长期记忆读取超时会跳过本轮注入。

实现入口见 [会话编排](agents/retail_agent.py)、[上下文编译](core/context_engine.py)、[长期记忆](memory/long_term.py) 和 [记忆存储](memory/store.py)。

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

## 会话流程与角色路由

```mermaid
flowchart TD
    A["用户消息或确认按钮"] --> B["prepare_state 读取状态并整理本轮请求"]
    B --> C{"route_agent 分流并选择角色"}
    C -->|按钮确认| D["confirm_action 按操作 ID 处理"]
    C -->|撤回| E["cancel_return 作废待确认操作"]
    C -->|业务请求或文字确认| F["业务角色执行 ReAct 循环"]
    F --> G["角色交接与结果汇总"]
    D --> H["update_result 核实业务事实并保存回复"]
    E --> H
    G --> H
    H --> I{"仍有已展示的待确认操作？"}
    I -->|是| J["wait_user 保存检查点并挂起"]
    J -->|恢复| B
    I -->|否| K["结束本轮"]
```

多角色模式按意图选择综合客服、技术支持、交易售后或人工交接角色。辅助角色默认关闭。启用时，辅助角色先执行只读任务，主角色最后处理业务操作。每个角色只能使用自己白名单内的工具。路由结果不能授予写权限。

按钮确认携带操作 ID，文字确认结合已展示的操作和用户原话判断。涉及多笔操作且对象不明确时，应先澄清。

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

## 产品手册 RAG

业务 Agent 结合对话确定产品型号，将问题改写成独立查询、英文关键词和备用查询。一次工具调用可拆成最多三个子问题。商品编号需要来自本轮已授权的订单查询，并通过语料目录中的 `manual_catalog.json` 映射到手册。型号不明确时追问用户。

```mermaid
flowchart LR
    A["按手册过滤"] --> B["BM25 倒排索引"]
    A --> C["向量召回"]
    B --> D["RRF 融合"]
    C --> D
    D --> E["Qwen 重排"]
    E --> F["检查子问题覆盖，必要时重试一次"]
    F --> G["合并命中，回查父块"]
    G --> H{"证据充分？"}
    H -->|否| I["说明证据不足"]
    H -->|是| J["核验引用、数值和语义支持"]
    J --> K["按原始文档渲染页码"]
```

最多保留 5 个直接命中，扩展后正文总预算为 12,000 字符。向量检索失败且有关键词结果时可退回 BM25，重排失败时保留 RRF 顺序。重排阈值默认 0.5，需用独立验证集校准。

### Qwen 配置示例

```dotenv
RETAIL_EMBEDDING_MODEL=qwen
RETAIL_ENABLE_MEMORY=true
RETAIL_MEMORY_EMBEDDING_MODEL=qwen
RETAIL_MANUAL_EMBEDDING_MODEL=qwen3.7-text-embedding-flash
```

长期记忆使用本地 Qwen3-Embedding-0.6B，需要准备 [模型文件和推理环境](mcp_tools/qwen_embedding.py)。手册使用云端模型时需配置 `DASHSCOPE_BASE_URL`、`DASHSCOPE_API_KEY` 和 `RETAIL_MANUAL_CORPUS_PATH`。建库时手册片段、检索时查询文本会发送到嵌入服务。两种模型输出均为 1,024 维，向量空间独立。更换模型后需分别重建对应索引。

实现入口见 [检索工具](mcp_tools/manual_pipeline.py)、[pgvector 索引](mcp_tools/pg_manual.py) 和 [回复校验](agents/manual_guard.py)。

## 控制台与回放

FastAPI 通过 SSE 推送执行事件。前端用 React 和 TypeScript 管理会话状态，用 SVG 绘制工作流。在线体验读取录制文件，实时调用需要启动本地服务。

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

### 受控 Skill 进化试点

用项目配置的模型跑一次待处理订单修改实验（会产生模型调用费用）。默认读取 `data/retail-assets/policy.md`，也可以通过 `--policy` 指定。每次使用新的输出目录。

```powershell
python -m evaluation.harness.skill_loop --out data/evaluation/modify-replay --ablate --trials 3
```

`--ablate` 只从基线副本移除试点规则，便于重做对照。省略时从当前 Skill 开始。每轮根据开发集失败类型从固定规则库追加操作指引，最多三轮。规则库位于 `evaluation/harness/modify_pilot.py`。模型看不到评分标签，生成内容不会写入 Skill。脚本只使用合成订单和三个绑定工具的真实定义，不调用写工具。

开发集用于提议和筛选候选，冻结后再按顺序比较验证集和留出集。每关要求严格通过数增加、逐例零回退、错误工具或错误参数的调用数为零。严格通过要求下一步调用和参数完全匹配，调用工具时不附加文字，应暂停时只回复文字。单纯不调用工具不代表解释正确。样例覆盖相同业务规则的不同措辞和参数，重复运行同一套件不能视作新的盲测。

查看输出目录的 `report.json`。仅通过所有关卡才产生 `review.diff` 供人工检查，程序不会自动覆盖正式 Skill。首次 deepseek-flash 试点中，留出集为 10 个场景各 3 组参数，调用决策与参数匹配从 16/30 升至 30/30，严格通过从 12/30 升至 18/30。该指标只覆盖已完成身份与订单查询后的单步决策，不衡量完整订单成功率。
