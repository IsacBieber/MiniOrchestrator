# MiniOrchestrator

一个轻量级的 **LiteLLM `CustomLLM` 插件**。**不新起服务、不加端口、开发者本机零安装**——直接在你们现有的 LiteLLM Proxy 里多暴露一个编排模型（如 `orchestrator` 或 `orch/<大脑>+<小模型>`）。

* 选普通模型（如 `deepseek-brain` / `qwen-worker`）→ **原样直通**，绝不会莫名其妙触发编排；
* 显式选编排模型（如 `orchestrator`）→ **进入双阶段编排状态机**，OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages`（Claude Code）、Virtual Key 鉴权与计费全部沿用 LiteLLM 原生能力。

---

## 2 步挂载到公司 LiteLLM

### 1. 放到 LiteLLM 运行环境中

```bash
git clone https://github.com/IsacBieber/MiniOrchestrator.git
# 方式 A：直接把 mini_orchestrator/ 目录放到 LiteLLM 的启动工作目录下
# 方式 B：或直接在 LiteLLM 所在的 Python 环境安装（纯标准库，零额外依赖）
pip install --no-deps -e ./MiniOrchestrator
```

### 2. 在 LiteLLM `config.yaml` 注册插件（8 行配置）

完整样例见 [examples/litellm_config.yaml](examples/litellm_config.yaml)：

```yaml
model_list:
  - model_name: deepseek-brain
    litellm_params:
      model: openai/deepseek-v4.1-flash
      api_base: http://H20_HOST:8000/v1
      api_key: "EMPTY"

  - model_name: qwen-worker
    litellm_params:
      model: openai/Qwen4-35B-A3B
      api_base: http://A100_HOST:8001/v1
      api_key: "EMPTY"

  # 显式编排模型（选它才触发编排）
  - model_name: orchestrator
    litellm_params:
      model: mini_orchestrator/deepseek-brain+qwen-worker

  # 可选通配：允许客户端自由配对，如 orch/deepseek-brain+qwen-worker
  - model_name: "orch/*"
    litellm_params:
      model: "mini_orchestrator/*"

litellm_settings:
  custom_provider_map:
    - provider: mini_orchestrator
      custom_handler: mini_orchestrator.provider.handler
```

重启 LiteLLM Proxy 即可。团队成员**不用装任何插件或脚本**，在各自 Harness（Claude Code / Cursor / OpenCode / Cline / Codex）里正常连 LiteLLM：
* 日常问答/单模型 → 选 `deepseek-brain` 或 `qwen-worker`；
* 需要“大脑规划 + 小模型快速执行” → 模型切到 `orchestrator`（或 `orch/<大脑>+<小模型>`）。

---

## 状态机是怎么跑的？

```text
新用户指令 ──▶ [PLAN 态 · H20 大脑]（仅放行只读工具 + 虚拟工具 exit_plan_mode）
                    │
                    ├─ 纯问答 / 不改代码 ──▶ 直接回复文本结束（不调小模型）
                    │
                    └─ 调 exit_plan_mode(plan, stop_conditions)
                         │  (插件在服务端同轮吞掉虚拟工具并无缝交接)
                         ▼
               [EXECUTE 态 · A100 小模型]（放行全工具 + 粘性路由 + escalate_to_planner）
                    │
                    ├─ 正常改文件 / 跑测试 ──▶ 透传给客户端执行（原生 Diff 审批）
                    │
                    └─ 满足任一条件自动弹回 PLAN 态：
                         1. 小模型主动调 escalate_to_planner
                         2. 连续 2 次相同报错 / 连续 3 次工具报错
                         3. 执行步数达到检查点（默认 12 步）
                         4. 用户发来新的 user 指令
```

* **流式 + 非流式全兼容**：流式模式下仅缓冲到工具名出现即可判断真假工具，真实工具实时透传，虚拟工具无感吞掉并原地切换模型输出。
* **跨模型清洗 & H20 减负**：切换模型时自动剥离对方模型的 `reasoning_content` / `thinking` 块；回退给大脑前自动保留最近 4 条 tool 结果并压缩更早的冗长输出，同时发往小模型固定携带 `X-Litellm-Session-Id: orch_<sid>_exec` 命中 A100 Prefix Cache。

---

## 环境变量调优（全部可选）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MINI_ORCH_PRESETS` | `{}` | JSON 预设映射，如 `'{"orch-fast":["deepseek-brain","qwen-worker"]}'` |
| `MINI_ORCH_SAME_ERROR_ESCALATE` | `2` | 连续相同报错多少次自动回退大脑 |
| `MINI_ORCH_CONSEC_ERROR_ESCALATE` | `3` | 连续任意工具报错多少次自动回退大脑 |
| `MINI_ORCH_REVIEW_STEPS` | `12` | Executor 连续执行多少步回大脑检查一次 |
| `MINI_ORCH_MAX_INTERNAL_HANDOFFS` | `2` | 单次 HTTP 请求内最多允许内部交接几次 |
| `MINI_ORCH_MAX_TURN_HANDOFFS` | `4` | 单轮用户任务最多交接几次（超出直接由大脑全工具收尾） |
| `MINI_ORCH_KEEP_RECENT_TOOLS` | `4` | 回退大脑时完整保留的最近 tool 结果条数 |
| `MINI_ORCH_COMPRESS_TOOL_CHARS` | `1200` | 超过该长度的旧 tool 输出在发往大脑前压缩 |
| `MINI_ORCH_HANDOFF_BANNER` | `true` | 流式切换模型时是否输出一行状态提示 |
| `MINI_ORCH_EXECUTOR_EXTRA_BODY` | `{}` | 单独传给小模型的 `extra_body`（如关思考 `'{"chat_template_kwargs":{"enable_thinking":false}}'`） |
| `MINI_ORCH_PLANNER_EXTRA_BODY` | `{}` | 单独传给大脑的 `extra_body` |
| `MINI_ORCH_READONLY_PATTERNS` | `""` | 追加允许 `PLAN` 态放行的只读工具正则（逗号或 JSON 数组） |
| `MINI_ORCH_SESSION_TTL_SEC` | `7200` | 会话状态内存缓存过期时间（秒） |

---

## 自动化测试

纯 Python 标准库 `unittest`，无需安装任何包：

```bash
python -m unittest discover -s tests -v
```
