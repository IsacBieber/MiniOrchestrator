"""Minimal built-in tool schemas and executors for the Qwen worker loop."""

from __future__ import annotations

import difflib
import os
from typing import Any, Dict, List, Tuple

from mini_orchestrator.config import Config
from mini_orchestrator.guard import (
    FileSnapshotTracker,
    GuardError,
    WorkspaceGuard,
    run_subprocess_with_timeout,
)

_READ_FILE_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file inside the workspace with line numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative or workspace path to read."},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200, max span 400)."},
            },
            "required": ["path"],
        },
    },
}

_EDIT_FILE_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Replace exact existing text in a file. Prefer this over write_file for existing files.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to modify."},
                "old_text": {"type": "string", "description": "Exact text block to find and replace."},
                "new_text": {"type": "string", "description": "Replacement text."},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}

_WRITE_FILE_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Create a new file or completely overwrite an existing file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to create or overwrite."},
                "content": {"type": "string", "description": "Full file content (UTF-8)."},
            },
            "required": ["path", "content"],
        },
    },
}

_RUN_COMMAND_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": "Run a shell command (tests, build, grep, etc.) in the workspace directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
            },
            "required": ["command"],
        },
    },
}

_FINISH_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Finish the worker task and report back to the orchestrator brain.",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["done", "blocked"],
                    "description": "'done' when completed and verified; 'blocked' when stuck or needing brain decision.",
                },
                "summary": {"type": "string", "description": "Concise summary of what was changed and verified."},
                "blocker": {"type": "string", "description": "Reason for blocking when status is 'blocked'."},
            },
            "required": ["status", "summary"],
        },
    },
}


def get_worker_tool_schemas(sandbox: str) -> List[Dict[str, Any]]:
    if sandbox == "read-only":
        return [_READ_FILE_SCHEMA, _FINISH_SCHEMA]
    return [_READ_FILE_SCHEMA, _EDIT_FILE_SCHEMA, _WRITE_FILE_SCHEMA, _RUN_COMMAND_SCHEMA, _FINISH_SCHEMA]


def truncate_head_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars < 200:
        return text[:max_chars]
    head = int(max_chars * 0.4)
    tail = max_chars - head - 80
    omitted = len(text) - head - tail
    return text[:head] + ("\n... [truncated %d chars] ...\n" % omitted) + text[-tail:]


def _find_close_line_hints(content: str, old_text: str) -> str:
    lines = content.splitlines()
    target_first = next((ln.strip() for ln in old_text.splitlines() if ln.strip()), "")
    if not target_first or not lines:
        return ""
    matches: List[Tuple[float, int, str]] = []
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if target_first in stripped or stripped in target_first:
            score = 0.99
        else:
            score = difflib.SequenceMatcher(None, target_first, stripped).ratio()
        if score >= 0.55:
            matches.append((score, idx, line[:120]))
    matches.sort(reverse=True)
    if not matches:
        return ""
    top = matches[:3]
    hint_lines = ["  L%d: %s" % (idx, txt) for _, idx, txt in top]
    return "\nClosest candidate lines in file:\n" + "\n".join(hint_lines)


def _match_line_numbers(content: str, needle: str) -> List[int]:
    lines: List[int] = []
    start = 0
    while True:
        pos = content.find(needle, start)
        if pos == -1:
            break
        line_no = content.count("\n", 0, pos) + 1
        lines.append(line_no)
        start = pos + max(1, len(needle))
        if len(lines) >= 10:
            break
    return lines


def execute_worker_tool(
    name: str,
    args: Dict[str, Any],
    guard: WorkspaceGuard,
    snapshot: FileSnapshotTracker,
    config: Config,
) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        if name == "read_file":
            path_arg = args.get("path")
            if not isinstance(path_arg, str):
                return False, "Error: 'path' must be a string.", {}
            abs_path, rel_posix = guard.check_read(path_arg)
            if not os.path.exists(abs_path) or not os.path.isfile(abs_path):
                return False, "Error: file does not exist: %s" % rel_posix, {}

            start_line = args.get("start_line", 1)
            end_line = args.get("end_line", 200)
            try:
                start_i = max(1, int(start_line))
                end_i = max(start_i, int(end_line))
            except (TypeError, ValueError):
                return False, "Error: start_line and end_line must be integers.", {}
            if end_i - start_i + 1 > 400:
                end_i = start_i + 399

            with open(abs_path, "rb") as fh:
                raw = fh.read()
            if b"\x00" in raw[:8192]:
                return False, "Error: '%s' appears to be a binary file (%d bytes)." % (rel_posix, len(raw)), {}

            text = raw.decode("utf-8", errors="replace")
            all_lines = text.splitlines()
            total = len(all_lines)
            if total == 0:
                return True, "[%s] (empty file, 0 lines)" % rel_posix, {"path": rel_posix}

            slice_end = min(total, end_i)
            if start_i > total:
                return True, "[%s] (total %d lines; start_line %d is past EOF)" % (rel_posix, total, start_i), {"path": rel_posix}

            numbered = [
                "%d: %s" % (idx, all_lines[idx - 1])
                for idx in range(start_i, slice_end + 1)
            ]
            header = "[%s] lines %d-%d of %d\n" % (rel_posix, start_i, slice_end, total)
            body = header + "\n".join(numbered)
            return True, truncate_head_tail(body, config.max_tool_output_chars), {"path": rel_posix}

        if name == "edit_file":
            path_arg = args.get("path")
            old_text = args.get("old_text")
            new_text = args.get("new_text")
            replace_all = bool(args.get("replace_all", False))
            if not isinstance(path_arg, str) or not isinstance(old_text, str) or not isinstance(new_text, str):
                return False, "Error: 'path', 'old_text', and 'new_text' must be strings.", {}
            if old_text == "":
                return False, "Error: 'old_text' cannot be empty. Use write_file to create or overwrite a file.", {}

            abs_path, rel_posix = guard.check_write(path_arg)
            if not os.path.exists(abs_path) or not os.path.isfile(abs_path):
                return False, "Error: file does not exist: %s (use write_file to create it)." % rel_posix, {}

            with open(abs_path, "rb") as fh:
                raw = fh.read()
            if b"\x00" in raw[:8192]:
                return False, "Error: cannot edit binary file '%s'." % rel_posix, {}
            content = raw.decode("utf-8", errors="replace")

            count = content.count(old_text)
            if count == 0:
                hints = _find_close_line_hints(content, old_text)
                return (
                    False,
                    "Error: 'old_text' not found in %s. Re-read the exact lines first.%s" % (rel_posix, hints),
                    {},
                )
            if count > 1 and not replace_all:
                line_nums = _match_line_numbers(content, old_text)
                return (
                    False,
                    "Error: 'old_text' matched %d times in %s (at lines %s). Provide more surrounding context or set replace_all=true."
                    % (count, rel_posix, line_nums),
                    {},
                )

            snapshot.record_before_write(rel_posix, abs_path)
            updated = content.replace(old_text, new_text) if replace_all else content.replace(old_text, new_text, 1)
            with open(abs_path, "wb") as fh:
                fh.write(updated.encode("utf-8"))

            replaced = count if replace_all else 1
            return True, "Edited %s (%d replacement(s))." % (rel_posix, replaced), {"wrote": rel_posix}

        if name == "write_file":
            path_arg = args.get("path")
            content = args.get("content")
            if not isinstance(path_arg, str) or not isinstance(content, str):
                return False, "Error: 'path' and 'content' must be strings.", {}
            abs_path, rel_posix = guard.check_write(path_arg)
            parent = os.path.dirname(abs_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            snapshot.record_before_write(rel_posix, abs_path)
            with open(abs_path, "wb") as fh:
                fh.write(content.encode("utf-8"))
            return True, "Wrote %s (%d bytes)." % (rel_posix, len(content.encode("utf-8"))), {"wrote": rel_posix}

        if name == "run_command":
            cmd = args.get("command")
            if not isinstance(cmd, str):
                return False, "Error: 'command' must be a string.", {}
            guard.check_command(cmd)
            exit_code, output, timed_out = run_subprocess_with_timeout(cmd, guard.root, config.cmd_timeout_sec)
            truncated = truncate_head_tail(output, config.max_tool_output_chars)
            status_line = "exit_code=%d timed_out=%s\n%s" % (exit_code, str(timed_out).lower(), truncated)
            return True, status_line.strip(), {
                "command": cmd,
                "exit_code": exit_code,
                "output": output,
                "timed_out": timed_out,
            }

        return False, "Error: unknown tool '%s'." % name, {}
    except GuardError as exc:
        return False, "Policy Guard Error: %s" % exc, {}
    except OSError as exc:
        return False, "Filesystem Error: %s" % exc, {}
