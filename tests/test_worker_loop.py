"""End-to-end tests for Worker loop, circuit breakers, and continue_worker using a stdlib mock HTTP server."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mini_orchestrator.config import Config  # noqa: E402
from mini_orchestrator.worker import continue_worker, dispatch_worker  # noqa: E402


class MockLiteLLMServer:
    """Thread-safe mock OpenAI/LiteLLM server recording all incoming requests."""

    def __init__(self, responder: Callable[[int, Dict[str, Any], Dict[str, str]], Dict[str, Any]]) -> None:
        self.responder = responder
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    body = json.dumps({"data": [{"id": "qwen-worker"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw)
                headers = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    idx = len(parent.requests)
                    parent.requests.append({"headers": headers, "body": payload})
                resp_payload = parent.responder(idx, payload, headers)
                body = json.dumps(resp_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_port
        self.base_url = "http://127.0.0.1:%d/v1" % self.port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "MockLiteLLMServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def _tool_resp(
    name: str,
    args: Any,
    call_id: str,
    reasoning: str = "",
) -> Dict[str, Any]:
    arg_str = args if isinstance(args, str) else json.dumps(args)
    msg: Dict[str, Any] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arg_str},
            }
        ],
    }
    if reasoning:
        msg["reasoning_content"] = reasoning
    return {
        "choices": [{"message": msg, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30},
    }


class TestWorkerLoop(unittest.TestCase):
    def _make_config(self, base_url: str, session_dir: str, mode: str = "auto") -> Config:
        return Config(
            base_url=base_url,
            api_key="sk-test-key",
            model="qwen-worker",
            max_steps=10,
            timeout_sec=30.0,
            http_timeout_sec=10.0,
            cmd_timeout_sec=10.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            session_dir=session_dir,
            user_id="bob@example.com",
            mode=mode,
        )

    def test_happy_path_and_continue_worker_sticky_session(self) -> None:
        verify_cmd = '"%s" -m unittest test_calc.py' % sys.executable

        def responder(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            if idx == 0:
                return _tool_resp("read_file", {"path": "calc.py"}, "c1", reasoning="Inspect calc.py first")
            if idx == 1:
                return _tool_resp(
                    "edit_file",
                    {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b + 1"},
                    "c2",
                )
            if idx == 2:
                return _tool_resp("run_command", {"command": verify_cmd}, "c3")
            if idx == 3:
                return _tool_resp(
                    "edit_file",
                    {"path": "calc.py", "old_text": "return a + b + 1", "new_text": "return a + b"},
                    "c4",
                )
            if idx == 4:
                return _tool_resp("run_command", {"command": verify_cmd}, "c5")
            if idx == 5:
                return _tool_resp(
                    "finish",
                    {"status": "done", "summary": "Fixed add() and verified tests pass."},
                    "c6",
                )
            # Follow-up from continue_worker (idx == 6, 7)
            if idx == 6:
                return _tool_resp(
                    "edit_file",
                    {"path": "calc.py", "old_text": "def add(a, b):", "new_text": "def add(a: int, b: int) -> int:"},
                    "c7",
                )
            return _tool_resp(
                "finish",
                {"status": "done", "summary": "Added type annotations."},
                "c8",
            )

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as sess_dir:
            with open(os.path.join(ws, "calc.py"), "w", encoding="utf-8") as fh:
                fh.write("def add(a, b):\n    return a - b\n")
            with open(os.path.join(ws, "test_calc.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import unittest\nfrom calc import add\n\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(2, 3), 5)\n"
                )

            with MockLiteLLMServer(responder) as srv:
                cfg = self._make_config(srv.base_url, sess_dir)
                report = dispatch_worker(
                    config=cfg,
                    goal="Fix add() so test_calc passes.",
                    target_files=["calc.py"],
                    verify_cmd=verify_cmd,
                    cwd=ws,
                    thinking=False,
                )

                self.assertEqual(report["status"], "done")
                self.assertEqual(report["changed_files"], ["calc.py"])
                self.assertEqual(report["verify_result"]["exit_code"], 0)
                self.assertIn("+    return a + b", report["diff"])

                # Verify sticky headers, user attribution, thinking override, and reasoning_content preservation
                session_ids = {r["headers"].get("x-litellm-session-id") for r in srv.requests}
                self.assertEqual(session_ids, {report["worker_id"]})
                self.assertEqual(srv.requests[0]["headers"].get("x-litellm-user"), "bob@example.com")
                self.assertEqual(srv.requests[0]["body"].get("user"), "bob@example.com")
                self.assertEqual(srv.requests[0]["body"]["chat_template_kwargs"]["enable_thinking"], False)
                assistant_msgs = [m for m in srv.requests[1]["body"]["messages"] if m.get("role") == "assistant"]
                self.assertEqual(assistant_msgs[0].get("reasoning_content"), "Inspect calc.py first")

                # Continue worker with follow-up feedback (note: finish(done) auto-runs verify_cmd!)
                follow = continue_worker(
                    config=cfg,
                    worker_id=report["worker_id"],
                    feedback="Add type annotations to add().",
                )
                self.assertEqual(follow["status"], "done")
                self.assertEqual(follow["worker_id"], report["worker_id"])
                self.assertEqual(follow["verify_result"]["exit_code"], 0)
                self.assertIn("+def add(a: int, b: int) -> int:", follow["diff"])
                self.assertNotIn("return a - b", follow["diff"])
                all_session_ids = {r["headers"].get("x-litellm-session-id") for r in srv.requests}
                self.assertEqual(all_session_ids, {report["worker_id"]})

    def test_repeated_verify_failure_trips_circuit_breaker(self) -> None:
        verify_cmd = '"%s" -c "import sys; print(\'boom failure\'); sys.exit(1)"' % sys.executable

        def responder(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            if idx == 0:
                return _tool_resp("run_command", {"command": verify_cmd}, "v1")
            if idx == 1:
                # Edit slightly or run again with exact same failure
                return _tool_resp("edit_file", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"}, "v2")
            if idx == 2:
                return _tool_resp("run_command", {"command": verify_cmd}, "v3")
            return _tool_resp("finish", {"status": "done", "summary": "unreachable"}, "v4")

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as sess_dir:
            with open(os.path.join(ws, "a.py"), "w", encoding="utf-8") as fh:
                fh.write("x = 1\n")
            with MockLiteLLMServer(responder) as srv:
                cfg = self._make_config(srv.base_url, sess_dir)
                report = dispatch_worker(
                    config=cfg,
                    goal="Run verify",
                    target_files=["a.py"],
                    verify_cmd=verify_cmd,
                    cwd=ws,
                )
                self.assertEqual(report["status"], "blocked")
                self.assertIn("Repeated identical verification failure", report["blocker"])
                self.assertEqual(report["steps_used"], 3)

    def test_malformed_json_recovery_and_3_tool_error_breaker(self) -> None:
        # Scenario A: 1 malformed JSON recovers on next step
        def responder_recover(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            if idx == 0:
                return _tool_resp("read_file", "{bad json", "m1")
            return _tool_resp("finish", {"status": "done", "summary": "Recovered."}, "m2")

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as sess_dir:
            with MockLiteLLMServer(responder_recover) as srv:
                cfg = self._make_config(srv.base_url, sess_dir)
                rep = dispatch_worker(config=cfg, goal="Recover", cwd=ws, sandbox="read-only")
                self.assertEqual(rep["status"], "done")
                self.assertEqual(rep["steps_used"], 2)

        # Scenario B: 3 consecutive tool errors -> blocked
        def responder_3err(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            return _tool_resp("edit_file", {"path": "missing_%d.py" % idx, "old_text": "a", "new_text": "b"}, "e%d" % idx)

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as sess_dir:
            with MockLiteLLMServer(responder_3err) as srv:
                cfg = self._make_config(srv.base_url, sess_dir)
                rep = dispatch_worker(config=cfg, goal="Fail 3 times", cwd=ws)
                self.assertEqual(rep["status"], "blocked")
                self.assertIn("3 consecutive", rep["blocker"])
                self.assertEqual(rep["steps_used"], 3)

    def test_repeated_identical_tool_call_breaker(self) -> None:
        def responder(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            return _tool_resp("read_file", {"path": "a.py"}, "r%d" % idx)

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as sess_dir:
            with open(os.path.join(ws, "a.py"), "w", encoding="utf-8") as fh:
                fh.write("hello\n")
            with MockLiteLLMServer(responder) as srv:
                cfg = self._make_config(srv.base_url, sess_dir)
                rep = dispatch_worker(config=cfg, goal="Read a.py", cwd=ws, sandbox="read-only")
                self.assertEqual(rep["status"], "blocked")
                self.assertIn("Repeated identical tool call", rep["blocker"])
                self.assertEqual(rep["steps_used"], 2)


    def test_trigger_gates_and_per_call_model_override(self) -> None:
        def responder(idx: int, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
            if idx == 0:
                return _tool_resp("edit_file", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"}, "e1")
            return _tool_resp("finish", {"status": "done", "summary": "Updated a.py"}, "f1")

        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as sess_dir:
            with open(os.path.join(ws, "a.py"), "w", encoding="utf-8") as fh:
                fh.write("x = 1\n")

            with MockLiteLLMServer(responder) as srv:
                # 1. manual & ask modes block dispatch without user_approved=True (0 HTTP requests)
                for gated_mode in ("manual", "ask"):
                    cfg_gated = self._make_config(srv.base_url, sess_dir, mode=gated_mode)
                    res = dispatch_worker(config=cfg_gated, goal="Edit a.py", cwd=ws, user_approved=False)
                    self.assertEqual(res["status"], "needs_user_approval")
                    self.assertEqual(res["mode"], gated_mode)
                    self.assertEqual(len(srv.requests), 0)

                # 2. off mode blocks even when user_approved=True
                cfg_off = self._make_config(srv.base_url, sess_dir, mode="off")
                res_off = dispatch_worker(config=cfg_off, goal="Edit a.py", cwd=ws, user_approved=True)
                self.assertEqual(res_off["status"], "disabled")
                self.assertEqual(len(srv.requests), 0)

                # 3. manual mode with user_approved=True + per-call model override succeeds and pins model
                cfg_manual = self._make_config(srv.base_url, sess_dir, mode="manual")
                res_ok = dispatch_worker(
                    config=cfg_manual,
                    goal="Edit a.py",
                    target_files=["a.py"],
                    cwd=ws,
                    model="custom-qwen-35b",
                    user_approved=True,
                )
                self.assertEqual(res_ok["status"], "done")
                self.assertEqual(res_ok["worker_model"], "custom-qwen-35b")
                self.assertEqual(srv.requests[0]["body"]["model"], "custom-qwen-35b")

                # continue_worker preserves the pinned model even when config.model is different
                cont = continue_worker(config=cfg_manual, worker_id=res_ok["worker_id"], feedback="Verify again")
                self.assertEqual(cont["worker_model"], "custom-qwen-35b")
                self.assertEqual(srv.requests[-1]["body"]["model"], "custom-qwen-35b")


if __name__ == "__main__":
    unittest.main()
