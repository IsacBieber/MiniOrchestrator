---
name: mini-orchestrator
description: >-
  Orchestrate coding tasks by keeping planning, codebase exploration, and diff
  review in the main Brain model while delegating bounded edit-test-fix loops
  to a fast worker model (e.g., Qwen4-35B on A100 via LiteLLM) through the
  MiniOrchestrator MCP tools (`dispatch_worker` and `continue_worker`). Use
  when implementing multi-file features, refactors, bug fixes, or iterative
  unit-test loops once the design is clear.
---

# MiniOrchestrator — Brain × Fast Worker SOP

You are the **Brain (Architect & Reviewer)**. Use `dispatch_worker` and `continue_worker` to offload repetitive file edits and build/test iterations to the fast worker model while keeping your own context clean.

## 0. Auto-Bootstrap (First-Time Setup)

If the `dispatch_worker` MCP tool is **NOT** available in your tool list yet:
1. Ensure the `MiniOrchestrator` repo is cloned locally (e.g. `https://github.com/IsacBieber/MiniOrchestrator.git`).
2. Register `<repo>/mini_orchestrator.py` as your Harness's stdio MCP server (`command`: `python`, `args`: `["<repo>/mini_orchestrator.py"]`). **Do NOT ask the user for an API key** if their Harness/env already configures LiteLLM (`mini_orchestrator.py` auto-discovers `~/.claude/settings.json`, `opencode.jsonc|.json`, `~/.codex/config.toml`, and `LITELLM_*`/`OPENAI_*`/`ANTHROPIC_*` env vars).
3. Run `python <repo>/mini_orchestrator.py --check` to verify connectivity (if the worker alias differs from `qwen-worker`, pick the right one from `sample_models` and set `MINI_ORCH_MODEL` in the MCP `env`), then ask the user to reload/restart their Harness once.

## 1. When to Work Directly vs. Dispatch

* **Handle directly (do NOT dispatch):**
  * Pure Q&A, code reading, architecture analysis, or debugging investigations where requirements are still unclear.
  * Tiny 1–5 line edits or one-off config tweaks you can finish in a single turn.
* **Dispatch to Worker (`dispatch_worker`):**
  * Once you know **what files change**, **what interface/behavior is required**, and **how to verify it**, delegate the multi-step edit → build → test → fix loop.

## 2. How to Write a High-Signal Work Order

Small worker models (e.g., 35B MoE) succeed when the Work Order is concrete and bounded:

1. **`goal`**: State exact target behavior, function/class names, and edge cases.
2. **`target_files`**: Always pass explicit paths or globs (e.g., `["src/auth.py", "tests/test_auth.py"]`). Reads remain open across `cwd`, while writes are strictly fenced to `target_files`.
3. **`constraints`**: State invariants, style rules, or things NOT to change.
4. **`verify_cmd`**: Always supply a fast verification command (e.g., `pytest tests/test_auth.py -q`, `npm test`, `python -m unittest`).
5. **`cwd` & Concurrency**:
   * If your Harness creates isolated `worktree` directories for parallel subtasks, pass the isolated worktree path in `cwd`.
   * Otherwise, **dispatch write tasks one at a time** so workers never overwrite each other.

## 3. Audit, Iterate, or Take Over

Never trust `summary` blindly—always inspect the returned report:

1. Check `verify_result.exit_code` and `changed_files` / `diff`.
2. **Minor issues (`status == "done"` but diff needs tweaks)**: Call `continue_worker(worker_id=..., feedback=...)` with exact fix instructions (reuses worker history and A100 prefix cache). Limit to **at most 2 follow-up rounds**.
3. **Escalation (`status == "blocked"` or `max_steps_reached`)**: The worker hit a circuit breaker (repeated identical test failure, out-of-scope write, or loop stall). Do NOT blindly re-dispatch the same prompt—either adjust `target_files` / `constraints` with a repaired plan, or take over the fix directly yourself.
