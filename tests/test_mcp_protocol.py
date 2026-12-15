"""Subprocess stdio tests for MCP JSON-RPC 2.0 protocol and --check CLI flag."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LAUNCHER = os.path.join(_REPO_ROOT, "mini_orchestrator.py")
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.test_worker_loop import MockLiteLLMServer, _tool_resp  # noqa: E402


def _send(proc: subprocess.Popen, payload: Dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    assert proc.stdin is not None
    proc.stdin.write(line.encode("utf-8"))
    proc.stdin.flush()


def _read_msg(proc: subprocess.Popen) -> Dict[str, Any]:
    assert proc.stdout is not None
    raw = proc.stdout.readline()
    if not raw:
        raise AssertionError("Unexpected EOF from MCP server stdout")
    return json.loads(raw.decode("utf-8"))


class TestMCPProtocol(unittest.TestCase):
    def test_mcp_stdio_handshake_tools_progress_and_errors(self) -> None:
        def responder(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            if idx == 0:
                return _tool_resp("write_file", {"path": "hello.txt", "content": "world\n"}, "w1")
            return _tool_resp("finish", {"status": "done", "summary": "Created hello.txt"}, "w2")

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as sess_dir, tempfile.TemporaryDirectory() as prefs_dir:
            prefs_path = os.path.join(prefs_dir, ".mini_orchestrator.json")
            with MockLiteLLMServer(responder) as srv:
                env = os.environ.copy()
                env["MINI_ORCH_BASE_URL"] = srv.base_url
                env["MINI_ORCH_API_KEY"] = "sk-mcp-test"
                env["MINI_ORCH_MODEL"] = "qwen-worker"
                env["MINI_ORCH_SESSION_DIR"] = sess_dir
                env["MINI_ORCH_PREFS_PATH"] = prefs_path
                env.pop("MINI_ORCH_MODE", None)

                proc = subprocess.Popen(
                    [sys.executable, _LAUNCHER],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
                try:
                    # 1. initialize
                    _send(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"protocolVersion": "2025-11-25", "capabilities": {}},
                        },
                    )
                    init_resp = _read_msg(proc)
                    self.assertEqual(init_resp["id"], 1)
                    self.assertEqual(init_resp["result"]["protocolVersion"], "2025-11-25")
                    self.assertIn("tools", init_resp["result"]["capabilities"])

                    # 2. notifications/initialized (must produce NO reply)
                    _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})

                    # 3. ping -> immediate id=2 reply proves notification had no reply
                    _send(proc, {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
                    ping_resp = _read_msg(proc)
                    self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 2, "result": {}})

                    # 4. tools/list
                    _send(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})
                    list_resp = _read_msg(proc)
                    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
                    self.assertEqual(tool_names, ["configure_worker", "dispatch_worker", "continue_worker"])

                    # 4b. Default mode is 'manual' -> dispatch without user_approved returns needs_user_approval
                    _send(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": 31,
                            "method": "tools/call",
                            "params": {
                                "name": "dispatch_worker",
                                "arguments": {"goal": "Write hello.txt", "cwd": ws},
                            },
                        },
                    )
                    gate_resp = _read_msg(proc)
                    gate_data = json.loads(gate_resp["result"]["content"][0]["text"])
                    self.assertEqual(gate_data["status"], "needs_user_approval")
                    self.assertEqual(gate_data["mode"], "manual")

                    # 4c. configure_worker list_models & set model + mode='auto' live without restart
                    _send(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": 32,
                            "method": "tools/call",
                            "params": {"name": "configure_worker", "arguments": {"action": "list_models"}},
                        },
                    )
                    models_resp = json.loads(_read_msg(proc)["result"]["content"][0]["text"])
                    self.assertTrue(models_resp["ok"])
                    self.assertIn("qwen-worker", models_resp["recommended_workers"])

                    _send(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": 33,
                            "method": "tools/call",
                            "params": {
                                "name": "configure_worker",
                                "arguments": {"action": "set", "model": "Qwen4-35B-A3B", "mode": "auto"},
                            },
                        },
                    )
                    set_resp = json.loads(_read_msg(proc)["result"]["content"][0]["text"])
                    self.assertTrue(set_resp["updated"])
                    self.assertEqual(set_resp["worker_model"], "Qwen4-35B-A3B")
                    self.assertEqual(set_resp["mode"], "auto")

                    # 5. tools/call with progressToken (auto mode now allows dispatch & uses new model)
                    _send(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "tools/call",
                            "params": {
                                "name": "dispatch_worker",
                                "arguments": {"goal": "Write hello.txt", "target_files": ["hello.txt"], "cwd": ws},
                                "_meta": {"progressToken": "tok-42"},
                            },
                        },
                    )
                    frames: List[Dict[str, Any]] = []
                    while True:
                        msg = _read_msg(proc)
                        frames.append(msg)
                        if msg.get("id") == 4:
                            break

                    progress_msgs = [f for f in frames if f.get("method") == "notifications/progress"]
                    self.assertGreaterEqual(len(progress_msgs), 2)
                    self.assertEqual(progress_msgs[0]["params"]["progressToken"], "tok-42")

                    final = frames[-1]
                    self.assertFalse(final["result"]["isError"])
                    report = json.loads(final["result"]["content"][0]["text"])
                    self.assertEqual(report["status"], "done")
                    self.assertEqual(report["worker_model"], "Qwen4-35B-A3B")
                    self.assertEqual(report["changed_files"], ["hello.txt"])

                    # 6. Unknown tool returns isError=True without crashing server
                    _send(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": 5,
                            "method": "tools/call",
                            "params": {"name": "no_such_tool", "arguments": {}},
                        },
                    )
                    err_resp = _read_msg(proc)
                    self.assertEqual(err_resp["id"], 5)
                    self.assertTrue(err_resp["result"]["isError"])

                    if proc.stdin:
                        proc.stdin.close()
                    rc = proc.wait(timeout=5)
                    self.assertEqual(rc, 0)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=3)
                    for pipe in (proc.stdin, proc.stdout, proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass

    def test_cli_check_probe(self) -> None:
        def responder(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            return {
                "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }

        with MockLiteLLMServer(responder) as srv:
            env = os.environ.copy()
            env["MINI_ORCH_BASE_URL"] = srv.base_url
            env["MINI_ORCH_API_KEY"] = "sk-check"
            env["MINI_ORCH_MODEL"] = "qwen-worker"
            res = subprocess.run(
                [sys.executable, _LAUNCHER, "--check"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr.decode("utf-8", errors="replace"))
            out = res.stdout.decode("utf-8", errors="replace")
            self.assertIn('"ok": true', out)
            self.assertIn('"model_listed": true', out)


if __name__ == "__main__":
    unittest.main()
