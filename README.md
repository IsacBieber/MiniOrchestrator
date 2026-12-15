# MiniOrchestrator

纯 Python 3.8+ 标准库（**零第三方依赖**）的 **MCP Server + Agent Skill**：当前窗口用强模型（规划大脑）做设计、审 diff，把高频「改代码 → 跑测试 → 修报错」闭环卸载给可选的快模型（执行 Worker，如 A100 上的 Qwen4-35B）。

---

## 安装用法（直接丢给你的 Agent 就行）

把本仓库链接或这篇 README 直接发给你的 Coding Agent（Claude Code / Cursor / OpenCode / Antigravity / Codex 等），说一句：**「帮我装一下 MiniOrchestrator」**。

### 给 Agent 的安装说明（3 步）

1. **拉取仓库并装 Skill**：如果本地还没有本仓库，先 `git clone https://github.com/IsacBieber/MiniOrchestrator.git`，再把 `skills/mini-orchestrator/SKILL.md` 复制到你当前 Harness 对应的 skills 目录。
2. **注册 stdio MCP Server**：在你的 Harness MCP 配置里新增一项 `mini-orchestrator`：
   * `command`: `python`（或当前可用的 `python3`）
   * `args`: `["<仓库绝对路径>/mini_orchestrator.py"]`
   * **不要手填 API Key**：`mini_orchestrator.py` 启动时会自动复用本机已有的环境变量（`LITELLM_*` / `OPENAI_*` / `ANTHROPIC_*`）或 Harness 配置（`~/.claude/settings.json`、`~/.config/opencode/opencode.jsonc|.json`、`~/.codex/config.toml`、`~/.mini_orchestrator.json`）。
3. **验证连通性并提示重载**：运行 `python <仓库绝对路径>/mini_orchestrator.py --check` 检查 `base_url`、`credential_source` 与可用模型，完成后提醒用户重载/重启一次 Harness 即可使用。

---

## 选模型 & 防莫名其妙触发（核心设计）

* **规划模型（Brain）**：就是你当前对话窗口正在用的模型，所见即所得。
* **执行模型（Worker）**：装好后在对话里直接用自然语言查和切换（会持久化到 `~/.mini_orchestrator.json`，**所有窗口立即生效**）：
  * `「看看 LiteLLM 上有哪些小模型」` → 调 `configure_worker(action="list_models")` 列出网关可用模型并标出推荐的小模型；
  * `「把执行模型换成 Qwen4-35B-A3B」` → 调 `configure_worker(action="set", model="Qwen4-35B-A3B")`；
  * `「这次用 xxx 跑」` → 单次调用 `dispatch_worker(..., model="xxx")` 临时覆盖。
* **4 种触发模式（默认 `manual`，绝不乱触发）**：
  * **`manual`（默认）**：完全不会擅自触发、也不烦人弹窗问；只有你明确说「交给小模型写 / 用 worker 跑」才会调，且服务端代码强制校验 `user_approved=true`。
  * **`ask`**：遇到多文件大改动时先问你一句再派。
  * **`auto`**：方案清楚后自动把局部「改-测-修」派给小模型（可通过说 `「以后自动用小模型」` 开启，随时说 `「恢复手动触发」` 或 `「关掉小模型」` 切回）。
  * **`off`**：服务端彻底拦截所有派单。

---

## 核心机制

* **3 个极简 MCP 工具**：`configure_worker`（查/换小模型与模式）、`dispatch_worker`（派单跑闭环）、`continue_worker`（按原会话与锁定模型续改）。
* **双轨上下文 + 5 道硬熔断**：试错与编译日志留在本地进程消化，只回传 `changed_files`、`verify_result` 和基于改动前内存快照算出的精确 `diff`；内置步数、总超时、同错 2 次、复读 2 次、3 连错自动熔断。
* **粘性路由与用户归因**：自动透传 `X-Litellm-Session-Id` 吃满 A100 Prefix Cache，自动携带 `user` / `X-Litellm-User`（`MINI_ORCH_USER` → `git config user.email` → 系统用户名）。
* **借用 Harness 能力**：不自研并发或 worktree，支持隔离的 Harness 把隔离目录传给 `cwd` 参数即可。

---

## 常用环境变量（全部可选）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MINI_ORCH_MODE` | `manual` | 触发模式：`manual` / `ask` / `auto` / `off`（持久化文件优先） |
| `MINI_ORCH_MODEL` | `qwen-worker` | 默认 Worker 模型别名（持久化文件优先） |
| `MINI_ORCH_BASE_URL` | 自动复用本机配置 | 网关地址（回退 `LITELLM_BASE_URL` / `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL`） |
| `MINI_ORCH_API_KEY` | 自动复用本机配置 | API Key（回退 `LITELLM_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_AUTH_TOKEN`） |
| `MINI_ORCH_EXTRA_BODY` | `{}` | 透传参数，如关思考 `'{"chat_template_kwargs":{"enable_thinking":false}}'` |
| `MINI_ORCH_MAX_STEPS` | `12` | 单次最大步数（硬上限 30） |
| `MINI_ORCH_TIMEOUT_SEC` | `300` | 单次调用总超时（秒） |

服务端 LiteLLM 粘性路由参考见 [examples/litellm_config.yaml](examples/litellm_config.yaml)。

---

## 测试

```bash
python -m unittest discover -s tests -v
```
