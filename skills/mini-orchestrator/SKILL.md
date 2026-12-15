---
name: mini-orchestrator
description: >-
  Manage and delegate coding sub-tasks to a selectable fast worker model via
  MiniOrchestrator MCP (`configure_worker`, `dispatch_worker`, `continue_worker`).
  Activate ONLY when: (1) the user explicitly asks to use a worker / small model
  / MiniOrchestrator, (2) the user wants to list, check, or switch the worker
  model or trigger mode (`manual` / `ask` / `auto` / `off`), or (3) trigger mode
  is `auto` (or `ask` after asking once) for a clearly scoped multi-file edit +
  test loop. Never silently trigger on normal Q&A or simple edits.
---

# MiniOrchestrator — Brain × Selectable Fast Worker SOP

* **Planning Model (Brain)**: Always the model active in your current Harness window.
* **Execution Model (Worker)**: Selectable via `configure_worker` (persisted in `~/.mini_orchestrator.json`) or overridden per task via `dispatch_worker(model=...)`.

## 0. Auto-Bootstrap (First-Time Setup)

If the `dispatch_worker` MCP tool is **NOT** available in your tool list yet:
1. Ensure the `MiniOrchestrator` repo is cloned locally (e.g. `https://github.com/IsacBieber/MiniOrchestrator.git`).
2. Register `<repo>/mini_orchestrator.py` as your Harness's stdio MCP server (`command`: `python`, `args`: `["<repo>/mini_orchestrator.py"]`). **Do NOT ask the user for an API key** if their Harness/env already configures LiteLLM (`mini_orchestrator.py` auto-discovers `~/.claude/settings.json`, `opencode.jsonc|.json`, `~/.codex/config.toml`, and `LITELLM_*`/`OPENAI_*`/`ANTHROPIC_*` env vars).
3. Run `python <repo>/mini_orchestrator.py --check` to verify connectivity, then ask the user to reload/restart their Harness once.

## 1. Rule 0 — Anti-Surprise Trigger Gate (`manual` by default)

First check `configure_worker(action="status")` if you are unsure of the active mode:

* **`manual` (default — zero surprise, zero nagging)**:
  * **NEVER** call `dispatch_worker` unless the user explicitly asks to offload/use the worker (e.g. "交给小模型写", "用 Qwen 跑", "用 worker 实现"). Do NOT ask every turn.
  * When the user explicitly asks, pass `user_approved: true`.
* **`ask`**:
  * For heavy multi-file coding + test-fix loops where a fast worker clearly saves time, ask the user once in one short sentence (naming the active `worker_model`), then pass `user_approved: true` only if they agree.
* **`auto`**:
  * Once the plan is clear and scoped, call `dispatch_worker` directly for bounded multi-file edit + verification loops (still handle Q&A, exploration, and tiny 1–5 line edits yourself).
* **`off`**:
  * Never dispatch; do everything directly.

The MCP server enforces this in code: `manual`/`ask` reject calls without `user_approved=true`, and `off` rejects all dispatches.

## 2. Selecting & Switching the Worker Model (Natural Language)

Handle these user requests directly via `configure_worker`:
* *"看看有哪些小模型 / 列出可用模型 / 当前用的哪个模型"* → call `configure_worker(action="list_models")` and `configure_worker(action="status")`, present `recommended_workers` clearly.
* *"执行模型换成 XXX / 用 XXX 当 worker"* → call `configure_worker(action="set", model="XXX")`.
* *"这次用 XXX 跑"* → call `dispatch_worker(..., model="XXX", user_approved=true)`.
* *"以后自动用小模型"* → `configure_worker(action="set", mode="auto")`.
* *"以后每次先问我"* → `configure_worker(action="set", mode="ask")`.
* *"恢复手动触发"* → `configure_worker(action="set", mode="manual")`.
* *"关掉小模型"* → `configure_worker(action="set", mode="off")`.

## 3. How to Write a High-Signal Work Order

When dispatching (`dispatch_worker`), keep the Work Order concrete and bounded:
1. **`goal`**: Exact target behavior, symbols, and edge cases.
2. **`target_files`**: Explicit paths or globs (e.g., `["src/auth.py", "tests/test_auth.py"]`). Reads stay open across `cwd`; writes are fenced to `target_files`.
3. **`constraints`**: Interface contracts or boundaries not to cross.
4. **`verify_cmd`**: Fast test/build command the worker must pass before `finish="done"`.
5. **`cwd` & Concurrency**: Pass isolated Harness worktree paths in `cwd`; otherwise dispatch write tasks one at a time.

## 4. Audit, Iterate, or Take Over

Never trust `summary` blindly—inspect `verify_result.exit_code`, `changed_files`, and `diff`:
* Minor fixes: call `continue_worker(worker_id=..., feedback=...)` (max 2 rounds).
* `blocked` or `max_steps_reached`: adjust the plan/scope or finish the fix directly yourself.
