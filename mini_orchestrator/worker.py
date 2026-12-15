"""Worker execution loop with deterministic circuit breakers and session persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from mini_orchestrator.config import Config
from mini_orchestrator.guard import (
    FileSnapshotTracker,
    GuardError,
    WorkspaceGuard,
    run_subprocess_with_timeout,
)
from mini_orchestrator.llm_client import LLMClient, LLMError
from mini_orchestrator.worker_tools import (
    execute_worker_tool,
    get_worker_tool_schemas,
    truncate_head_tail,
)

ProgressCallback = Optional[Callable[[int, int, str], None]]

WORKER_SYSTEM_PROMPT = """You are a fast, disciplined local coding worker executing a scoped Work Order inside a repository.

Rules:
1. Stay strictly within the Work Order's goal, constraints, and target_files.
2. Read the relevant files first before editing. Prefer edit_file over write_file for existing files.
3. Never run destructive git commands or push changes.
4. If verify_cmd is provided, run it via run_command after your edits and make sure it passes before calling finish(status="done").
5. If you are stuck on the same failure, need files outside target_files, or encounter a missing design decision, call finish(status="blocked", summary=..., blocker=...) immediately instead of guessing.
6. When finished, call the finish tool concisely."""


@dataclass
class WorkerSession:
    worker_id: str
    cwd: str
    goal: str
    model: str = ""
    target_files: List[str] = field(default_factory=list)
    constraints: str = ""
    verify_cmd: str = ""
    sandbox: str = "workspace-write"
    thinking: Union[str, bool] = "auto"
    messages: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "cwd": self.cwd,
            "goal": self.goal,
            "model": self.model,
            "target_files": self.target_files,
            "constraints": self.constraints,
            "verify_cmd": self.verify_cmd,
            "sandbox": self.sandbox,
            "thinking": self.thinking,
            "messages": self.messages,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkerSession":
        return cls(
            worker_id=str(data["worker_id"]),
            cwd=str(data["cwd"]),
            goal=str(data.get("goal") or ""),
            model=str(data.get("model") or ""),
            target_files=list(data.get("target_files") or []),
            constraints=str(data.get("constraints") or ""),
            verify_cmd=str(data.get("verify_cmd") or ""),
            sandbox=str(data.get("sandbox") or "workspace-write"),
            thinking=data.get("thinking", "auto"),
            messages=list(data.get("messages") or []),
            created_at=float(data.get("created_at") or time.time()),
            updated_at=float(data.get("updated_at") or time.time()),
        )


def _session_path(config: Config, worker_id: str) -> str:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", worker_id)
    return os.path.join(config.session_dir, safe_id + ".json")


def _prune_old_sessions(config: Config) -> None:
    if not os.path.isdir(config.session_dir):
        return
    entries: List[Tuple[float, str]] = []
    for name in os.listdir(config.session_dir):
        if not name.endswith(".json"):
            continue
        full = os.path.join(config.session_dir, name)
        try:
            entries.append((os.path.getmtime(full), full))
        except OSError:
            pass
    if len(entries) <= config.max_sessions:
        return
    entries.sort()
    for _, path in entries[: len(entries) - config.max_sessions]:
        try:
            os.remove(path)
        except OSError:
            pass


def save_session(config: Config, session: WorkerSession) -> None:
    os.makedirs(config.session_dir, exist_ok=True)
    session.updated_at = time.time()
    path = _session_path(config, session.worker_id)
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as fh:
        fh.write(json.dumps(session.to_dict(), ensure_ascii=False, indent=2).encode("utf-8"))
    os.replace(tmp_path, path)
    _prune_old_sessions(config)


def load_session(config: Config, worker_id: str) -> WorkerSession:
    if not worker_id or not isinstance(worker_id, str):
        raise ValueError("worker_id must be a non-empty string.")
    path = _session_path(config, worker_id)
    if not os.path.isfile(path):
        raise ValueError("Unknown worker_id '%s' (session not found in %s)." % (worker_id, config.session_dir))
    with open(path, "rb") as fh:
        data = json.loads(fh.read().decode("utf-8"))
    return WorkerSession.from_dict(data)


def _format_work_order(
    goal: str,
    target_files: List[str],
    constraints: str,
    verify_cmd: str,
    sandbox: str,
) -> str:
    lines = ["## Work Order", "**Goal:** %s" % goal.strip()]
    lines.append("**Sandbox:** %s" % sandbox)
    if target_files:
        lines.append("**Allowed Target Files (writes strictly restricted to these):** %s" % ", ".join(target_files))
    else:
        lines.append("**Allowed Target Files:** Any non-.git file inside workspace")
    if constraints.strip():
        lines.append("**Constraints:** %s" % constraints.strip())
    if verify_cmd.strip():
        lines.append("**Verification Command (must pass before finish='done'):** `%s`" % verify_cmd.strip())
    return "\n".join(lines)


def _normalize_error_signature(cmd: str, exit_code: int, output: str) -> str:
    tail = output[-600:] if output else ""
    normalized = re.sub(r"\b\d+(?:\.\d+)?s\b", "<TIME>", tail)
    normalized = re.sub(r"0x[0-9a-fA-F]+", "<ADDR>", normalized)
    payload = "%s|%d|%s" % (cmd.strip(), exit_code, normalized.strip())
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:16]


def _normalize_verify_output(output: str, max_chars: int = 1800) -> str:
    if len(output) <= max_chars:
        return output.strip()
    return ("... [head omitted] ...\n" + output[-max_chars:]).strip()


def _parse_thinking_arg(raw: Any) -> Union[str, bool]:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return "auto"


def _emit_progress(cb: ProgressCallback, step: int, max_steps: int, message: str) -> None:
    if cb is not None:
        try:
            cb(step, max_steps, message)
        except Exception:
            pass


def _run_verify_cmd(
    verify_cmd: str,
    guard: WorkspaceGuard,
    config: Config,
) -> Dict[str, Any]:
    guard.check_command(verify_cmd)
    exit_code, output, timed_out = run_subprocess_with_timeout(verify_cmd, guard.root, config.cmd_timeout_sec)
    return {
        "command": verify_cmd,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "raw_output": output,
        "output_tail": _normalize_verify_output(output),
    }


def _commands_match(executed_cmd: str, verify_cmd: str) -> bool:
    return " ".join(executed_cmd.strip().split()) == " ".join(verify_cmd.strip().split())


def _run_loop(
    session: WorkerSession,
    config: Config,
    max_steps: int,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    guard = WorkspaceGuard(
        cwd=session.cwd,
        target_files=session.target_files,
        sandbox=session.sandbox,
        extra_blocked_patterns=config.extra_blocked_cmds,
    )
    snapshot = FileSnapshotTracker()
    before_git = snapshot.capture_git_status(guard.root)
    client = LLMClient(config)
    tools = get_worker_tool_schemas(session.sandbox)

    eff_max_steps = max(1, min(int(max_steps), config.hard_max_steps))
    t_start = time.monotonic()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    steps_used = 0
    final_status = "max_steps_reached"
    final_summary = ""
    final_blocker = ""
    last_verify_result: Optional[Dict[str, Any]] = None
    has_unverified_writes = False

    last_verify_sig = ""
    consecutive_same_verify_fail = 0
    last_tool_sig = ""
    consecutive_same_tool_call = 0
    consecutive_tool_errors = 0

    for step in range(1, eff_max_steps + 1):
        elapsed = time.monotonic() - t_start
        remaining = config.timeout_sec - elapsed
        if remaining <= 1.0:
            final_status = "timeout"
            final_blocker = "Worker wall-clock timeout (%.1fs) exceeded before step %d." % (config.timeout_sec, step)
            break

        eff_worker_model = session.model.strip() if session.model.strip() else config.model
        _emit_progress(
            progress_cb,
            step,
            eff_max_steps,
            "Step %d/%d: querying worker model (%s)" % (step, eff_max_steps, eff_worker_model),
        )

        try:
            resp = client.chat(
                messages=session.messages,
                tools=tools,
                worker_id=session.worker_id,
                thinking_override=session.thinking,
                timeout_sec=min(config.http_timeout_sec, remaining),
                model_override=eff_worker_model,
            )
        except LLMError as exc:
            final_status = "blocked"
            final_blocker = "LLM request failed: %s" % exc
            break

        steps_used = step
        usage = resp.get("usage") or {}
        total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        total_completion_tokens += int(usage.get("completion_tokens") or 0)

        content = resp.get("content") or ""
        reasoning = resp.get("reasoning_content")
        tool_calls = resp.get("tool_calls") or []

        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": content}
        if config.preserve_reasoning and reasoning is not None:
            assistant_msg["reasoning_content"] = reasoning
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        session.messages.append(assistant_msg)

        if not tool_calls:
            # Worker stopped calling tools and gave plain text.
            if session.verify_cmd.strip() and session.sandbox != "read-only" and has_unverified_writes:
                try:
                    vres = _run_verify_cmd(session.verify_cmd, guard, config)
                    last_verify_result = {
                        "command": vres["command"],
                        "exit_code": vres["exit_code"],
                        "output_tail": vres["output_tail"],
                    }
                    if vres["exit_code"] == 0 and not vres["timed_out"]:
                        has_unverified_writes = False
                        final_status = "done"
                        final_summary = content.strip() or "Completed edits and verification passed."
                    else:
                        final_status = "blocked"
                        final_summary = content.strip()
                        final_blocker = "Auto-verification failed (exit_code=%d)." % vres["exit_code"]
                except GuardError as exc:
                    final_status = "blocked"
                    final_blocker = str(exc)
            else:
                final_status = "done"
                final_summary = content.strip() or "Worker completed without tool calls."
            break

        should_stop = False
        for tc in tool_calls:
            tc_id = str(tc.get("id") or ("call_%d_%d" % (step, len(session.messages))))
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            tool_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")

            if isinstance(raw_args, dict):
                parsed_args: Optional[Dict[str, Any]] = raw_args
                parse_err = ""
            elif isinstance(raw_args, str):
                stripped_args = raw_args.strip() or "{}"
                try:
                    loaded = json.loads(stripped_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                        parse_err = ""
                    else:
                        parsed_args = None
                        parse_err = "Tool arguments JSON must be an object."
                except json.JSONDecodeError as exc:
                    parsed_args = None
                    parse_err = "Invalid JSON in tool arguments: %s" % exc
            else:
                parsed_args = {}
                parse_err = ""

            if parsed_args is None:
                consecutive_tool_errors += 1
                err_msg = "Error parsing arguments for tool '%s': %s. Please emit valid JSON object arguments." % (
                    tool_name,
                    parse_err,
                )
                session.messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                if consecutive_tool_errors >= 3:
                    final_status = "blocked"
                    final_blocker = "3 consecutive tool argument/execution errors; last: %s" % err_msg
                    should_stop = True
                    break
                continue

            call_sig = hashlib.sha256(
                ("%s:%s" % (tool_name, json.dumps(parsed_args, sort_keys=True, ensure_ascii=False))).encode("utf-8")
            ).hexdigest()[:16]
            if call_sig == last_tool_sig:
                consecutive_same_tool_call += 1
            else:
                last_tool_sig = call_sig
                consecutive_same_tool_call = 1

            if consecutive_same_tool_call >= 2 and tool_name != "finish":
                final_status = "blocked"
                final_blocker = "Repeated identical tool call '%s' twice in a row; aborting loop." % tool_name
                session.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": "Aborted: repeated identical tool call detected.",
                    }
                )
                should_stop = True
                break

            _emit_progress(progress_cb, step, eff_max_steps, "Step %d/%d: %s" % (step, eff_max_steps, tool_name))

            if tool_name == "finish":
                req_status = str(parsed_args.get("status") or "done").strip().lower()
                if req_status not in ("done", "blocked"):
                    req_status = "blocked"
                req_summary = str(parsed_args.get("summary") or "").strip()
                req_blocker = str(parsed_args.get("blocker") or "").strip()

                if (
                    req_status == "done"
                    and session.verify_cmd.strip()
                    and session.sandbox != "read-only"
                    and has_unverified_writes
                ):
                    try:
                        vres = _run_verify_cmd(session.verify_cmd, guard, config)
                    except GuardError as exc:
                        final_status = "blocked"
                        final_summary = req_summary
                        final_blocker = str(exc)
                        session.messages.append({"role": "tool", "tool_call_id": tc_id, "content": str(exc)})
                        should_stop = True
                        break

                    last_verify_result = {
                        "command": vres["command"],
                        "exit_code": vres["exit_code"],
                        "output_tail": vres["output_tail"],
                    }
                    if vres["exit_code"] == 0 and not vres["timed_out"]:
                        has_unverified_writes = False
                        final_status = "done"
                        final_summary = req_summary or "Completed and verified."
                        session.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": "Auto-verification passed (exit_code=0). Task finalized.",
                            }
                        )
                        should_stop = True
                        break

                    # Verification failed on finish("done")
                    vsig = _normalize_error_signature(vres["command"], vres["exit_code"], vres["raw_output"])
                    if vsig == last_verify_sig:
                        consecutive_same_verify_fail += 1
                    else:
                        last_verify_sig = vsig
                        consecutive_same_verify_fail = 1

                    if consecutive_same_verify_fail >= 2 or step >= eff_max_steps:
                        final_status = "blocked"
                        final_summary = req_summary
                        final_blocker = (
                            "Verification failed on finish (exit_code=%d); repeated=%dx."
                            % (vres["exit_code"], consecutive_same_verify_fail)
                        )
                        session.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": "Verification failed (exit_code=%d). Stopping.\n%s"
                                % (vres["exit_code"], vres["output_tail"]),
                            }
                        )
                        should_stop = True
                        break

                    # Feed failure back so worker can fix it on remaining steps
                    session.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": (
                                "Rejected finish(status='done') because verify_cmd `%s` failed (exit_code=%d):\n%s\n"
                                "Fix the issue and re-run verify_cmd, or call finish(status='blocked')."
                            )
                            % (vres["command"], vres["exit_code"], truncate_head_tail(vres["raw_output"], 3000)),
                        }
                    )
                    continue

                final_status = req_status
                final_summary = req_summary
                final_blocker = req_blocker
                session.messages.append({"role": "tool", "tool_call_id": tc_id, "content": "Acknowledged finish."})
                should_stop = True
                break

            ok, tool_output, meta = execute_worker_tool(tool_name, parsed_args, guard, snapshot, config)
            session.messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_output})

            if ok:
                consecutive_tool_errors = 0
                if "wrote" in meta:
                    has_unverified_writes = True
                if tool_name == "run_command":
                    cmd_str = str(meta.get("command") or "")
                    exit_code = int(meta.get("exit_code") if meta.get("exit_code") is not None else -1)
                    timed_out = bool(meta.get("timed_out"))
                    raw_out = str(meta.get("output") or "")
                    is_verify = bool(session.verify_cmd.strip()) and _commands_match(cmd_str, session.verify_cmd)
                    if is_verify:
                        last_verify_result = {
                            "command": cmd_str,
                            "exit_code": exit_code,
                            "output_tail": _normalize_verify_output(raw_out),
                        }
                        if exit_code == 0 and not timed_out:
                            has_unverified_writes = False
                            last_verify_sig = ""
                            consecutive_same_verify_fail = 0
                        else:
                            vsig = _normalize_error_signature(cmd_str, exit_code, raw_out)
                            if vsig == last_verify_sig:
                                consecutive_same_verify_fail += 1
                            else:
                                last_verify_sig = vsig
                                consecutive_same_verify_fail = 1
                            if consecutive_same_verify_fail >= 2:
                                final_status = "blocked"
                                final_blocker = (
                                    "Repeated identical verification failure (2x) running `%s` (exit_code=%d)."
                                    % (cmd_str, exit_code)
                                )
                                should_stop = True
                                break
            else:
                consecutive_tool_errors += 1
                if consecutive_tool_errors >= 3:
                    final_status = "blocked"
                    final_blocker = "3 consecutive tool errors; last: %s" % tool_output
                    should_stop = True
                    break

        if should_stop:
            break

    if final_status == "max_steps_reached" and not final_blocker:
        final_blocker = "Reached max_steps=%d before worker called finish." % eff_max_steps

    changed_files, untracked_or_cmd_changed, diff_text = snapshot.build_diff_report(
        guard.root, config.max_diff_chars, before_git=before_git
    )
    save_session(config, session)

    return {
        "worker_id": session.worker_id,
        "worker_model": session.model.strip() if session.model.strip() else config.model,
        "status": final_status,
        "steps_used": steps_used,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "token_usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
        },
        "summary": final_summary,
        "blocker": final_blocker,
        "changed_files": changed_files,
        "untracked_or_cmd_changed": untracked_or_cmd_changed,
        "verify_result": last_verify_result,
        "diff": diff_text,
    }


def dispatch_worker(
    config: Config,
    goal: str,
    target_files: Optional[List[str]] = None,
    constraints: str = "",
    verify_cmd: str = "",
    cwd: Optional[str] = None,
    sandbox: str = "workspace-write",
    max_steps: Optional[int] = None,
    thinking: Any = "auto",
    model: Optional[str] = None,
    user_approved: bool = False,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    eff_model = model.strip() if isinstance(model, str) and model.strip() else config.model

    if config.mode == "off":
        return {
            "status": "disabled",
            "mode": "off",
            "worker_model": eff_model,
            "message": (
                "MiniOrchestrator is currently OFF. Do not dispatch; ask the user or enable via "
                "configure_worker(action='set', mode='manual'|'ask'|'auto')."
            ),
        }

    if config.mode in ("manual", "ask") and not bool(user_approved):
        return {
            "status": "needs_user_approval",
            "mode": config.mode,
            "worker_model": eff_model,
            "message": (
                "User approval is required in '%s' mode before dispatching worker model '%s'. "
                "Confirm with the user (or wait for an explicit delegation request) and re-call with user_approved=true."
                % (config.mode, eff_model)
            ),
        }

    if not goal or not isinstance(goal, str) or not goal.strip():
        raise ValueError("'goal' must be a non-empty string.")
    eff_cwd = cwd.strip() if isinstance(cwd, str) and cwd.strip() else (config.default_workspace or os.getcwd())
    if not os.path.isdir(eff_cwd):
        raise GuardError("Workspace directory does not exist: %s" % eff_cwd)

    clean_targets = [str(x).strip() for x in (target_files or []) if str(x).strip()]
    eff_sandbox = sandbox if sandbox in ("workspace-write", "read-only") else "workspace-write"
    eff_thinking = _parse_thinking_arg(thinking)
    if eff_thinking == "auto":
        eff_thinking = config.default_thinking
    eff_max_steps = config.max_steps if max_steps is None else int(max_steps)

    worker_id = "w_" + uuid.uuid4().hex[:12]
    work_order = _format_work_order(goal, clean_targets, constraints or "", verify_cmd or "", eff_sandbox)

    session = WorkerSession(
        worker_id=worker_id,
        cwd=os.path.realpath(os.path.abspath(eff_cwd)),
        goal=goal.strip(),
        model=eff_model,
        target_files=clean_targets,
        constraints=(constraints or "").strip(),
        verify_cmd=(verify_cmd or "").strip(),
        sandbox=eff_sandbox,
        thinking=eff_thinking,
        messages=[
            {"role": "system", "content": WORKER_SYSTEM_PROMPT},
            {"role": "user", "content": work_order},
        ],
    )
    return _run_loop(session, config, eff_max_steps, progress_cb=progress_cb)


def continue_worker(
    config: Config,
    worker_id: str,
    feedback: str,
    verify_cmd: Optional[str] = None,
    target_files: Optional[List[str]] = None,
    max_steps: int = 8,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    if config.mode == "off":
        return {
            "status": "disabled",
            "mode": "off",
            "worker_id": worker_id,
            "message": "MiniOrchestrator is currently OFF.",
        }
    if not feedback or not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("'feedback' must be a non-empty string.")
    session = load_session(config, worker_id)
    if verify_cmd is not None:
        session.verify_cmd = str(verify_cmd).strip()
    if target_files is not None:
        session.target_files = [str(x).strip() for x in target_files if str(x).strip()]

    followup_parts = ["## Follow-up Feedback from Orchestrator", feedback.strip()]
    if session.target_files:
        followup_parts.append("**Allowed Target Files:** %s" % ", ".join(session.target_files))
    if session.verify_cmd:
        followup_parts.append("**Verification Command:** `%s`" % session.verify_cmd)
    session.messages.append({"role": "user", "content": "\n".join(followup_parts)})

    return _run_loop(session, config, int(max_steps), progress_cb=progress_cb)
