# MiniOrchestrator

把 `orchestrator` 放进公司现有的 LiteLLM 模型列表。用户只选一次模型。DeepSeek V4.1 Flash 1214 负责规划和复核，Qwen4-35B-A3B 负责执行和验证。两者的交接在 Proxy 内完成，选择普通模型仍走原路由。

```json
{"model":"orchestrator","messages":[{"role":"user","content":"给这个解析器补上空输入处理，给出代码和测试。"}]}
```

以上就是一次 Chat Completions 请求的完整正文。也支持 LiteLLM 的 Responses 和 Anthropic Messages 转换路径。客户端沿用已有的网关地址和鉴权，不用安装编排插件、认识内部工具、拆分任务或添加专用会话头。

## 谁来执行工具

| 部署方式 | 客户端要做什么 | 能做到什么 |
| --- | --- | --- |
| 纯聊天 | 发送普通消息 | 简单问题由 DeepSeek 直接回答。复杂生成任务可在一次请求内转给千问，交付文本、代码或补丁。没有工作区时不能改文件或跑测试。 |
| 仅网关工具 | 发送普通消息。即使 IDE 附带工具，网关也会忽略这些定义 | 管理员登记可信操作并开启 `gateway_only`。网关自己调用工具、回填结果、复核并返回答案。适合同一模型入口跨客户端使用。 |
| 兼容已有客户端工具 | 按标准协议传入工具并回传结果 | 默认沿用客户端工作区、文件和终端权限。插件只决定由哪个模型申请哪个动作。 |

**推荐的公司部署**　要让所有入口拥有一致的执行环境，使用第二行。工作区和执行权限须由公司自己的工具适配器提供。示例只做 JSON 规范化，默认插件没有服务器文件、终端或网络操作工具。

## 管理员接入

1. 在运行 LiteLLM Proxy 的 Python 环境安装插件。从仓库根目录运行 `python -m pip install --no-deps -e .`，或使用 `python -m pip install --no-deps mini_orchestrator-0.3.0rc1-py3-none-any.whl`。
2. 参考[完整配置](examples/litellm_config.yaml)，填入两个模型组的实际服务 ID、地址和凭据。两个后端都要支持函数调用，千问还需支持强制工具选择。示例模型名不能证明内网加载了指定权重。
3. 把下面两项合并到现有配置并重载 Proxy。普通用户在 `/v1/models` 中能看到 `orchestrator` 后即可选择。通过原有网关权限限制可选的模型组，避免内层模型组再指向本插件。

```yaml
model_list:
  - model_name: orchestrator
    litellm_params:
      model: mini_orchestrator/deepseek-brain+qwen-worker
    model_info:
      mode: chat
      supports_function_calling: true

litellm_settings:
  custom_provider_map:
    - provider: mini_orchestrator
      custom_handler: mini_orchestrator.provider.handler
```

**试用仅网关工具模式**　将 [gateway_handler.py](examples/gateway_handler.py) 放到 Proxy 的 Python 导入路径，将上面的 `custom_handler` 改成 `gateway_handler.handler`。示例设定了 `config.gateway_only = True`，可用“把 `{"b":2,"a":1}` 转成按键排序的紧凑 JSON，并核验结果”试跑。只设 `MINI_ORCH_GATEWAY_ONLY=1` 而没有登记工具时，仍可双模型生成文本。

**接公司工具**　用 `GatewayTool` 显式登记工具名、参数结构和异步回调。回调收到 `ToolContext` 和参数对象，返回 `ToolResult`。模型和调用方都不能通过请求注册回调。适配器负责参数校验、鉴权、隔离、幂等、实际操作审批和结果大小控制。`scope` 是用于区分请求来源的摘要，不能作为授权凭证。代理请求被整体重发时不能保证操作只执行一次。

只有明确声明 `read_only=True` 的网关工具可供规划阶段使用。还需声明 `parallel_safe=True` 才能让同一轮相邻的独立读取并发。写操作按顺序执行。回调超时或抛异常后，插件暂停，需核对外部操作是否已完成。客户端主动指定 `tool_choice=none` 会禁用所有真实工具。

## 与 Antigravity 逐项对应

依据 [Google 对 Orchestrator 的公开说明](https://antigravity.google/docs/models/#orchestrator)。同一任务只由一个模型决定当前步骤，工具可以有界并发。Google 没有在该说明中公布内部提示词、复核间隔和上下文算法。这里的默认值是本项目的工程选择。

| 流程 | 本插件的实现与边界 |
| --- | --- |
| 每条指令从只读规划开始 | `PLAN` 只提供允许的读取操作。解释和审查直接回答，已确定的小改动交短计划。是否需要改动由规划模型判断。 |
| 给执行模型具体计划 | `exit_plan_mode` 传递步骤、验证和退回条件，在同一请求内部切换模型。空计划会暂停。 |
| 千问执行并验证 | `EXECUTE` 按计划使用获准工具。完成后可直接收尾，减少一次固定复核。验证是否充分仍依赖模型与工具证据。 |
| 失败或设计不明时退回 | 同一检查失败两次可强制复核。遇到接口不符、范围变化或决策缺失时，提示千问主动调用 `enter_plan_mode`。 |
| 长任务和用户插话 | `REVIEW_DUE` 只允许提交原因、已做事项、验证结果和剩余工作。报告不完整时明确标记证据不足。模型不能借此轮再发写操作。 |
| 规划模型复核 | DeepSeek 对照原计划、报告、工具结果和最新指令，按需只读补查，决定继续、修订或结束。只有正常的定期复核且明确同意继续时，才把下次检查间隔从 12 次放宽至最多 24 次。 |
| 相同模型和思考参数 | 比较模型组与角色配置。相同且没有审批或取消要求时直通，不同参数仍可交接。 |

## 审批、会话和历史

- **先看计划**　常用的“只给计划，等我确认”等表述会触发等待。保留上条计划并回复“批准”，或回复“批准 MO-编号”。修改计划后，旧编号失效。自然语言识别有局限，企业需要每次交接前审批时请设 `MINI_ORCH_REQUIRE_APPROVAL=1`。此开关不限制普通问答。客户端工具的只读识别基于名称，真实权限要由工具执行端控制。
- **续接**　没有专用会话 ID 也能工作。客户端需保留常规消息历史，并原样回传工具调用 ID，一批并行结果一次送齐。相同开场白和相同后端调用 ID 不合并会话。任务过期、结果重复或不匹配时暂停。保留的历史越完整，模型越容易核对现场。
- **身份**　调用方的网关密钥、项目、团队和终端用户等信息在可用时参与会话隔离。不同用户应使用独立的受信身份。共享密钥下，用户自己填写的 `user` 或 `metadata.user_id` 只能帮助区分请求，不能替代鉴权。
- **Responses 续接**　无状态部署请在 `input` 中带回常规历史。实测 LiteLLM 1.114.2 的转换路径只带 `previous_response_id` 会在到达插件之前返回 400。该版本的代理需要能从数据库中的用量日志恢复历史。本示例没有开启提示词落库。插件的 SQLite 会话库与该功能相互独立。
- **插话**　有工具调用记录或稳定会话 ID 时可以关联原任务。支持 `metadata.session_id`、`metadata.conversation_id`、`X-Litellm-Session-Id`、`X-Session-Id` 等。既无会话 ID 又只有一句新话时，无法定位仍在运行的匿名请求。新的已识别请求会阻止迟到的旧操作提交，已经交给外部执行的动作仍需执行端中止。
- **存储**　每进程默认内存 SQLite。单机多进程可用 `MINI_ORCH_SESSION_DB` 指向同一台主机上的本地文件，目录应已存在并限制访问。文件会保存计划、报告、会话摘要和调用索引。多主机需将相关请求送到同一状态存储，当前不含分布式状态库。模型实例的[路由亲和性](https://docs.litellm.ai/docs/routing)不能共享编排状态。
- **长历史**　较早的长文本按批缩短，优先保留最近结果、识别出的失败和非文本结果。模型可通过 `mini_orch_read_result` 在当前请求的原始历史中恢复最多两条，不重复执行工具。无法恢复客户端已丢弃的历史。
- **思考字段**　[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)对带工具的历史有额外要求。插件仅在本进程的有界内存中暂存工具回合的不透明字段，按任务、模型、角色和调用内容核对后回放。不会写入插件状态库或公开回复。进程切换、重启或缓存未命中后，严格模式会把缺少对应字段的历史作为引用资料。具体推理服务仍需验证。
- **协议**　`exit_plan_mode`、`enter_plan_mode`、`escalate_to_planner` 和 `mini_orch_read_result` 是预留名。插件在内部消化这些调用。客户端工具流会先拼接校验，普通文本可逐段输出。强制复核、等待审批和网关代执行时会缓冲相关回复，可能增加首字延迟。

## 常用配置

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `MINI_ORCH_GATEWAY_ONLY` | `false` | 忽略客户端工具。关闭时优先使用客户端提供的工具，未提供时可使用服务器已登记工具 |
| `MINI_ORCH_MAX_GATEWAY_CALLS` / `MINI_ORCH_GATEWAY_TIMEOUT_SEC` | `24` / `30` | 单请求网关工具数量上限和每次回调的超时秒数 |
| `MINI_ORCH_GATEWAY_PARALLEL_READS` | `4` | 单批独立只读操作并发上限，设为 1 即串行 |
| `MINI_ORCH_REQUIRE_APPROVAL` | `false` | 新执行计划须用户批准 |
| `MINI_ORCH_REVIEW_STEPS` / `MINI_ORCH_MAX_REVIEW_STEPS` | `12` / `24` | 按执行模型调用轮数复核，设为相同值即固定间隔 |
| `MINI_ORCH_SAME_ERROR_ESCALATE` / `MINI_ORCH_CONSEC_ERROR_ESCALATE` | `2` / `3` | 同一检查或错误、连续失败的复核阈值 |
| `MINI_ORCH_MAX_INTERNAL_HANDOFFS` / `MINI_ORCH_MAX_TURN_HANDOFFS` | `4` / `16` | 单次请求和一轮用户任务的交接上限，超过会暂停 |
| `MINI_ORCH_KEEP_RECENT_TOOLS` / `MINI_ORCH_COMPRESS_TOOL_CHARS` / `MINI_ORCH_COMPACT_BATCH` | `4` / `1200` / `4` | 保留最近结果数、每条旧文本目标字符数、处理批量。批量为 0 关闭压缩 |
| `MINI_ORCH_REPLAY_MIB` / `MINI_ORCH_STRICT_TOOL_HISTORY` | `16` / `auto` | 不透明字段缓存容量，设为 0 关闭。严格历史兼容可设 `true` 或 `false`，自动时通过组名中的 `deepseek` 识别 |
| `MINI_ORCH_SESSION_DB` / `MINI_ORCH_SESSION_TTL_SEC` / `MINI_ORCH_MAX_SESSIONS` | 内存 / `7200` / `2000` | 状态库位置、空闲过期秒数、容量 |
| `MINI_ORCH_PLANNER_EXTRA_BODY` / `MINI_ORCH_EXECUTOR_EXTRA_BODY` | `{}` | 各自的后端参数，例如部署支持的思考开关 |
| `MINI_ORCH_READONLY_PATTERNS` | 空 | 管理员额外信任的客户端只读工具名正则 |
| `MINI_ORCH_PRESETS` / `MINI_ORCH_HANDOFF_BANNER` | `{}` / `false` | 预设模型配对和流式交接提示 |

## 本地验收

```bash
python -m unittest discover -s tests -v
python tests/benchmark.py
python tests/benchmark.py --steps 48 100 --no-confirm

# 以下测试额外需要 LiteLLM，本次验证版本为 litellm[proxy]==1.114.2
python tests/sdk_roundtrip.py
python tests/proxy_roundtrip.py
```

基准使用固定脚本和每轮 4 KiB 的工具结果，统计模型调用次数与累计消息、工具定义的 UTF-8 JSON 字节数。`--repo` 可指向另一份兼容源码做对照。这个数字不等于实际 token 数或端到端耗时。

Proxy 验收使用回环地址的模拟模型服务、临时配置和测试密钥，禁止 Proxy 测试子进程连接外部模型。在离线机器上可预先缓存 `cl100k_base` 和 `o200k_base`，并将 `CUSTOM_TIKTOKEN_CACHE_DIR` 指向缓存目录。两种安装配置均测试 Chat Completions、Responses 和 Messages 的流式与非流式。上线前需用实际模型、工具权限及 Virtual Key 复测任务成功率、延迟和计费。
