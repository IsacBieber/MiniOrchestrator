# MiniOrchestrator

纯 Python 3.8+ 标准库（**零第三方依赖**）的 **MCP Server + Agent Skill**：主会话用强模型（Brain）规划和审 diff，通过 MCP 把高频「改代码 → 跑测试 → 修报错」闭环卸载给快模型（Worker，如 A100 上的 Qwen4-35B）。

---

## 安装用法（直接丢给你的 Agent 就行）

把本仓库链接或这篇 README 直接发给你的 Coding Agent（Claude Code / Cursor / OpenCode / Antigravity / Codex 等），说一句：**「帮我装一下 MiniOrchestrator」**。

### 给 Agent 的安装说明（3 步）

1. **拉取仓库并装 Skill**：如果本地还没有本仓库，先 `git clone https://github.com/IsacBieber/MiniOrchestrator.git`，再把 `skills/mini-orchestrator/SKILL.md` 复制到你当前 Harness 对应的 skills 目录。
2. **注册 stdio MCP Server**：在你的 Harness MCP 配置里新增一项 `mini-orchestrator`：
   * `command`: `python`（或当前可用的 `python3`）
   * `args`: `["<仓库绝对路径>/mini_orchestrator.py"]`
   * **不要手填 API Key**：`mini_orchestrator.py` 启动时会自动复用本机已有的环境变量（`LITELLM_*` / `OPENAI_*` / `ANTHROPIC_*`）或 Harness 配置（`~/.claude/settings.json`、`~/.config/opencode/opencode.jsonc|.json`、`~/.codex/config.toml`、`~/.mini_orchestrator.json`）。若需指定小模型别名，只需在 `env` 中加 `"MINI_ORCH_MODEL": "<你的qwen模型名>"`（默认 `qwen-worker`）。
3. **验证连通性并提示重载**：运行 `python <仓库绝对路径>/mini_orchestrator.py --check` 检查 `base_url`、`credential_source` 与返回模型（若默认 `qwen-worker` 与实际别名不一致，从输出的 `sample_models` 挑一个填到 `MINI_ORCH_MODEL`），完成后提醒用户重载/重启一次 Harness 即可使用。

---

## 核心机制

* **极简 MCP 接口**：只暴露 `dispatch_worker` 和 `continue_worker`，Worker 内部只带 5 个工具（`read_file`、`edit_file`、`write_file`、`run_command`、`finish`）。
* **双轨上下文 + 5 道硬熔断**：试错与编译日志留在本地进程消化，只回传 `changed_files`、`verify_result` 和基于改动前内存快照算出的精确 `diff`；内置步数、总超时、同错 2 次、复读 2 次、3 连错自动熔断。
* **粘性路由与用户归因**：自动透传 `X-Litellm-Session-Id` 吃满 A100 Prefix Cache，自动携带 `user` / `X-Litellm-User`（`MINI_ORCH_USER` → `git config user.email` → 系统用户名）。
* **借用 Harness 能力**：不自研并发或 worktree，支持隔离的 Harness 把隔离目录传给 `cwd` 参数即可。

---

## 常用环境变量（全部可选，仅需覆盖默认行为时填写）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MINI_ORCH_MODEL` | `qwen-worker` | Worker 模型别名（可填环境变量 `WORKER_MODEL`） |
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
