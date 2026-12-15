"""Zero-dependency MCP stdio (JSON-RPC 2.0) server for MiniOrchestrator."""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO, Dict, List, Optional

from mini_orchestrator import __version__
from mini_orchestrator.config import Config
from mini_orchestrator.worker import continue_worker, dispatch_worker

_SUPPORTED_PROTOCOL_VERSIONS = {
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
}
_DEFAULT_PROTOCOL_VERSION = "2025-03-26"

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "dispatch_worker",
        "description": (
            "Dispatch a scoped coding or verification Work Order to the fast local worker model "
            "(e.g., Qwen4-35B via LiteLLM). Runs a bounded synchronous edit-test-fix loop in cwd "
            "and returns a compact report with changed_files, verify_result, and isolated diff."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "Clear, concrete objective for the worker to accomplish.",
                },
                "target_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Allowed file paths or globs for writes (strongly recommended to prevent drift). "
                        "Reads are still allowed anywhere inside cwd."
                    ),
                },
                "constraints": {
                    "type": "string",
                    "description": "Interface contracts, style constraints, or boundaries not to cross.",
                },
                "verify_cmd": {
                    "type": "string",
                    "description": "Shell command (test/build/lint) the worker must pass before finish='done'.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Target workspace directory (defaults to process cwd or MINI_ORCH_WORKSPACE).",
                },
                "sandbox": {
                    "type": "string",
                    "enum": ["workspace-write", "read-only"],
                    "description": "Write policy inside cwd (default: workspace-write).",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum LLM/tool steps for this worker run (default 12, hard cap 30).",
                },
                "thinking": {
                    "type": ["string", "boolean"],
                    "description": "Thinking mode override: 'auto' (default), true, or false.",
                },
            },
            "required": ["goal"],
        },
    },
    {
        "name": "continue_worker",
        "description": (
            "Continue an existing worker session by worker_id with focused review feedback. "
            "Preserves conversation history and X-Litellm-Session-Id sticky routing for prefix cache reuse."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "worker_id": {
                    "type": "string",
                    "description": "The worker_id returned by a previous dispatch_worker call.",
                },
                "feedback": {
                    "type": "string",
                    "description": "Specific follow-up instructions or fixes requested by the orchestrator.",
                },
                "verify_cmd": {
                    "type": "string",
                    "description": "Optional updated verification command.",
                },
                "target_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional updated list of allowed write paths/globs.",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum steps for this follow-up run (default 8).",
                },
            },
            "required": ["worker_id", "feedback"],
        },
    },
]


def _negotiate_protocol_version(client_version: Any) -> str:
    if isinstance(client_version, str):
        if client_version in _SUPPORTED_PROTOCOL_VERSIONS or client_version.startswith("2025-"):
            return client_version
    return _DEFAULT_PROTOCOL_VERSION


class MCPServer:
    """Line-delimited UTF-8 JSON-RPC 2.0 MCP server over stdio."""

    def __init__(
        self,
        config: Config,
        stdin_stream: Optional[BinaryIO] = None,
        stdout_stream: Optional[BinaryIO] = None,
    ) -> None:
        self.config = config
        self._in: BinaryIO = stdin_stream if stdin_stream is not None else sys.stdin.buffer
        self._out: BinaryIO = stdout_stream if stdout_stream is not None else sys.stdout.buffer

    def _write_message(self, payload: Dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        self._out.write(line.encode("utf-8"))
        self._out.flush()

    def _send_result(self, req_id: Any, result: Dict[str, Any]) -> None:
        self._write_message({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _send_error(self, req_id: Any, code: int, message: str) -> None:
        self._write_message(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": code, "message": message},
            }
        )

    def _send_progress(self, token: Any, progress: int, total: int, message: str) -> None:
        if token is None:
            return
        self._write_message(
            {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": token,
                    "progress": progress,
                    "total": total,
                    "message": message,
                },
            }
        )

    def _handle_tools_call(self, req_id: Any, params: Dict[str, Any]) -> None:
        name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            self._send_result(
                req_id,
                {
                    "content": [{"type": "text", "text": "Invalid arguments: expected JSON object."}],
                    "isError": True,
                },
            )
            return

        meta = params.get("_meta")
        progress_token = meta.get("progressToken") if isinstance(meta, dict) else None

        def _progress_cb(step: int, total: int, msg: str) -> None:
            self._send_progress(progress_token, step, total, msg)

        try:
            if name == "dispatch_worker":
                report = dispatch_worker(
                    config=self.config,
                    goal=arguments.get("goal", ""),
                    target_files=arguments.get("target_files"),
                    constraints=arguments.get("constraints", ""),
                    verify_cmd=arguments.get("verify_cmd", ""),
                    cwd=arguments.get("cwd"),
                    sandbox=arguments.get("sandbox", "workspace-write"),
                    max_steps=arguments.get("max_steps"),
                    thinking=arguments.get("thinking", "auto"),
                    progress_cb=_progress_cb if progress_token is not None else None,
                )
            elif name == "continue_worker":
                report = continue_worker(
                    config=self.config,
                    worker_id=arguments.get("worker_id", ""),
                    feedback=arguments.get("feedback", ""),
                    verify_cmd=arguments.get("verify_cmd"),
                    target_files=arguments.get("target_files"),
                    max_steps=int(arguments.get("max_steps", 8)),
                    progress_cb=_progress_cb if progress_token is not None else None,
                )
            else:
                self._send_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": "Unknown tool: %s" % name}],
                        "isError": True,
                    },
                )
                return

            self._send_result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(report, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            )
        except Exception as exc:
            self.config.log_debug("tools/call '%s' error: %s" % (name, exc))
            self._send_result(
                req_id,
                {
                    "content": [{"type": "text", "text": "MiniOrchestrator error: %s" % exc}],
                    "isError": True,
                },
            )

    def handle_message(self, msg: Dict[str, Any]) -> None:
        has_id = "id" in msg and msg["id"] is not None
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if not has_id:
            # JSON-RPC notifications must never receive a response.
            return

        if method == "initialize":
            proto = _negotiate_protocol_version(params.get("protocolVersion"))
            self._send_result(
                req_id,
                {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mini-orchestrator", "version": __version__},
                },
            )
            return

        if method == "ping":
            self._send_result(req_id, {})
            return

        if method == "tools/list":
            self._send_result(req_id, {"tools": MCP_TOOLS})
            return

        if method == "tools/call":
            self._handle_tools_call(req_id, params)
            return

        self._send_error(req_id, -32601, "Method not found: %s" % method)

    def serve_forever(self) -> None:
        while True:
            raw_line = self._in.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                self._send_error(None, -32700, "Parse error: %s" % exc)
                continue
            if not isinstance(msg, dict):
                self._send_error(None, -32600, "Invalid Request: expected JSON object.")
                continue
            self.handle_message(msg)
