"""Async tests for OrchestratorEngine (streaming & non-streaming handoffs, escalations, anti-ping-pong)."""

from __future__ import annotations

import json
import os
import sys
import unittest
from typing import Any, AsyncIterator, Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mini_orchestrator.config import OrchestratorConfig  # noqa: E402
from mini_orchestrator.engine import OrchestratorEngine  # noqa: E402
from mini_orchestrator.tool_policy import VIRTUAL_ESCALATE, VIRTUAL_EXIT_PLAN  # noqa: E402


def _tool(name: str) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def _tc(tc_id: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": tc_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class TestOrchestratorEngine(unittest.IsolatedAsyncioTestCase):
    async def test_plain_qa_uses_planner_only(self) -> None:
        calls: List[Dict[str, Any]] = []

        async def backend(model, messages, tools, stream, headers, extra_body, passthrough) -> Any:
            calls.append({"model": model, "tools": tools, "headers": headers})
            return {
                "choices": [{"message": {"role": "assistant", "content": "42"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }

        engine = OrchestratorEngine(OrchestratorConfig())
        res = await engine.run_completion(
            model="mini_orchestrator/deepseek-brain+qwen-worker",
            messages=[{"role": "user", "content": "What is 6*7?"}],
            tools=[],
            metadata={},
            headers={"authorization": "Bearer sk-u1"},
            user="alice",
            passthrough_params={},
            backend_call=backend,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "deepseek-brain")
        self.assertEqual(res["content"], "42")
        self.assertEqual(res["usage"]["total_tokens"], 12)

    async def test_non_streaming_full_lifecycle_handoff_and_escalation(self) -> None:
        calls: List[Dict[str, Any]] = []
        plan_tools_seen: List[List[str]] = []

        async def backend(model, messages, tools, stream, headers, extra_body, passthrough) -> Any:
            idx = len(calls)
            calls.append({"model": model, "tools": [t["function"]["name"] for t in tools], "headers": headers, "extra_body": extra_body})
            if idx == 0:
                # Turn 1: Planner in PLAN state -> reads file first (Edit/Bash hidden!)
                plan_tools_seen.append([t["function"]["name"] for t in tools])
                return {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("c1", "Read", {"path": "a.py"})]}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                }
            if idx == 1:
                # Turn 2: Planner finishes reading -> calls virtual exit_plan_mode
                return {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("c2", VIRTUAL_EXIT_PLAN, {"plan": "Edit a.py to return x+1", "stop_conditions": "If test fails"})]}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10},
                }
            if idx == 2:
                # Same HTTP turn, seamlessly handed off to Executor -> emits Edit
                return {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("c3", "Edit", {"path": "a.py"})]}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 15},
                }
            if idx == 3:
                # Turn 3: 1st identical error stays in EXECUTE -> Executor retries Edit
                return {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("c3b", "Edit", {"path": "a.py"})]}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 5},
                }
            if idx == 4:
                # On the second failure only the progress report tool is available.
                self.assertEqual(model, "qwen-worker")
                self.assertEqual(calls[-1]["tools"], ["enter_plan_mode"])
                self.assertEqual(passthrough["tool_choice"], "required")
                return {"choices": [{"message": {"role": "assistant", "tool_calls": [
                    _tc("review", "enter_plan_mode", {"reason": "second failure", "summary": "inspected a.py",
                                                         "verified": "two failed edits", "remaining": "repair edit"})
                ]}, "finish_reason": "tool_calls"}]}
            if idx == 5:
                self.assertIn("two failed edits", messages[0]["content"])
                self.assertIn("Edit a.py to return x+1", messages[0]["content"])
                self.assertEqual(calls[-1]["tools"], ["Read", VIRTUAL_EXIT_PLAN])
                return {
                    "choices": [{"message": {"role": "assistant", "content": "I will fix the design."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 8},
                }
            # Turn 5: mixed real + virtual -> strips virtual
            return {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("c4", "Read", {"path": "b.py"}), _tc("c5", VIRTUAL_EXIT_PLAN, {"plan": "p"})]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        cfg = OrchestratorConfig(
            same_error_escalate=2,
            executor_extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        engine = OrchestratorEngine(cfg)
        client_tools = [_tool("Read"), _tool("Edit"), _tool("Bash")]
        meta = {"session_id": "sess-xyz"}

        # Turn 1: PLAN read
        r1 = await engine.run_completion("mini_orchestrator/deepseek-brain+qwen-worker", [{"role": "user", "content": "Fix a.py"}], client_tools, meta, {}, "u1", {}, backend)
        self.assertEqual(r1["model_used"], "deepseek-brain")
        self.assertEqual(plan_tools_seen[0], ["Read", VIRTUAL_EXIT_PLAN])
        self.assertEqual(r1["tool_calls"][0]["function"]["name"], "Read")

        # Turn 2: Planner calls exit_plan_mode -> seamlessly hands off to qwen-worker in SAME request!
        msgs_t2 = [
            {"role": "user", "content": "Fix a.py"},
            {"role": "assistant", "content": "", "tool_calls": [_tc("c1", "Read", {"path": "a.py"})]},
            {"role": "tool", "tool_call_id": "c1", "content": "def f(): return x"},
        ]
        r2 = await engine.run_completion("mini_orchestrator/deepseek-brain+qwen-worker", msgs_t2, client_tools, meta, {}, "u1", {}, backend)
        self.assertEqual(r2["model_used"], "qwen-worker")
        self.assertEqual(r2["state"], "EXECUTE")
        self.assertEqual(r2["tool_calls"][0]["function"]["name"], "Edit")
        self.assertEqual(r2["usage"]["total_tokens"], 95)  # 30+10 + 40+15 combined!
        self.assertTrue(calls[2]["headers"]["X-Litellm-Session-Id"].endswith("_exec"))
        self.assertEqual(calls[2]["extra_body"]["chat_template_kwargs"]["enable_thinking"], False)

        # Turn 3 & 4: Two identical tool errors auto-escalate back to deepseek-brain!
        err_msgs_1 = msgs_t2 + [
            {"role": "assistant", "content": "", "tool_calls": [_tc("c3", "Edit", {"path": "a.py"})]},
            {"role": "tool", "tool_call_id": "c3", "content": "exit_code=1\nAssertionError: identical"},
        ]
        r3 = await engine.run_completion("mini_orchestrator/deepseek-brain+qwen-worker", err_msgs_1, client_tools, meta, {}, "u1", {}, backend)
        self.assertEqual(r3["model_used"], "qwen-worker")  # 1st error stays in EXECUTE

        err_msgs_2 = err_msgs_1 + [
            {"role": "assistant", "content": "", "tool_calls": [_tc("c3b", "Edit", {"path": "a.py"})]},
            {"role": "tool", "tool_call_id": "c3b", "content": "exit_code=1\nAssertionError: identical"},
        ]
        r4 = await engine.run_completion("mini_orchestrator/deepseek-brain+qwen-worker", err_msgs_2, client_tools, meta, {}, "u1", {}, backend)
        self.assertEqual(r4["model_used"], "deepseek-brain")  # 2nd identical error escalated to Planner
        self.assertEqual(r4["content"], "I will fix the design.")

        # Turn 5: mixed real + virtual -> strips virtual
        r_mixed = await engine.run_completion("mini_orchestrator/deepseek-brain+qwen-worker", [{"role": "user", "content": "New prompt"}], client_tools, meta, {}, "u1", {}, backend)
        self.assertEqual(len(r_mixed["tool_calls"]), 1)
        self.assertEqual(r_mixed["tool_calls"][0]["function"]["name"], "Read")

    async def test_streaming_swallows_virtual_tool_and_bridges_executor(self) -> None:
        calls: List[str] = []

        async def stream_backend(model, messages, tools, stream, headers, extra_body, passthrough) -> AsyncIterator[Dict[str, Any]]:
            calls.append(model)
            if len(calls) == 1:
                # Planner streams a bit of text, then virtual exit_plan_mode in split JSON chunks
                async def _gen_plan() -> AsyncIterator[Dict[str, Any]]:
                    yield {"choices": [{"delta": {"content": "Planning..."}, "finish_reason": None}]}
                    yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "vp_1", "type": "function", "function": {"name": VIRTUAL_EXIT_PLAN, "arguments": "{\"plan\":"}}]}, "finish_reason": None}]}
                    yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"Edit x.py\"}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 12}}

                return _gen_plan()

            # Executor streams real Edit tool call in split chunks
            async def _gen_exec() -> AsyncIterator[Dict[str, Any]]:
                yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_exec_1", "type": "function", "function": {"name": "Edit", "arguments": "{\"file\":"}}]}, "finish_reason": None}]}
                yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"x.py\"}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 25, "completion_tokens": 8}}

            return _gen_exec()

        cfg = OrchestratorConfig(emit_handoff_banner=True)
        engine = OrchestratorEngine(cfg)
        chunks: List[Dict[str, Any]] = []
        async for ch in engine.run_streaming(
            model="mini_orchestrator/deepseek-brain+qwen-worker",
            messages=[{"role": "user", "content": "Edit x.py"}],
            tools=[_tool("Read"), _tool("Edit")],
            metadata={"session_id": "s-stream"},
            headers={},
            user="u1",
            passthrough_params={},
            backend_call=stream_backend,
        ):
            chunks.append(ch)

        self.assertEqual(calls, ["deepseek-brain", "qwen-worker"])
        texts = "".join(c["text"] for c in chunks if c.get("text"))
        self.assertIn("Planning...", texts)
        self.assertIn("handing off to `qwen-worker`", texts)

        tool_chunks = [c["tool_use"] for c in chunks if c.get("tool_use") is not None]
        self.assertEqual(len(tool_chunks), 2)
        self.assertEqual(tool_chunks[0]["function"]["name"], "Edit")
        self.assertEqual(tool_chunks[0]["id"], "call_exec_1")
        joined_args = "".join(tc["function"]["arguments"] for tc in tool_chunks)
        self.assertEqual(joined_args, '{"file":"x.py"}')
        # Virtual tool MUST never leak
        for tc in tool_chunks:
            self.assertNotEqual(tc["function"]["name"], VIRTUAL_EXIT_PLAN)

        self.assertTrue(chunks[-1]["is_finished"])
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 95)  # 50+12 + 25+8

    async def test_executor_escalation_and_auto_error_fuse_and_antipingpong(self) -> None:
        calls: List[str] = []

        async def backend(model, messages, tools, stream, headers, extra_body, passthrough) -> Any:
            calls.append(model)
            # First turn: exit_plan_mode
            if len(calls) == 1:
                return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("v1", VIRTUAL_EXIT_PLAN, {"plan": "Do step 1"})]}, "finish_reason": "tool_calls"}], "usage": {}}
            if len(calls) == 2:
                return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("e1", "Bash", {"cmd": "pytest"})]}, "finish_reason": "tool_calls"}], "usage": {}}
            if len(calls) == 3:
                # 1st error still in EXECUTE -> Executor calls escalate_to_planner!
                return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [_tc("v2", VIRTUAL_ESCALATE, {"reason": "Missing fixture"})]}, "finish_reason": "tool_calls"}], "usage": {}}
            # Escalated back to Planner in same request!
            return {"choices": [{"message": {"role": "assistant", "content": "Planner took over."}, "finish_reason": "stop"}], "usage": {}}

        cfg = OrchestratorConfig(same_error_escalate=2, max_turn_handoffs=3)
        engine = OrchestratorEngine(cfg)
        tools = [_tool("Read"), _tool("Bash")]
        meta = {"session_id": "esc-1"}

        r1 = await engine.run_completion("mini_orchestrator/brain+worker", [{"role": "user", "content": "Run tests"}], tools, meta, {}, "u", {}, backend)
        self.assertEqual(r1["model_used"], "worker")
        self.assertEqual(calls, ["brain", "worker"])

        # Send tool failure -> worker calls escalate_to_planner -> Planner takes over seamlessly
        r2 = await engine.run_completion(
            "mini_orchestrator/brain+worker",
            [
                {"role": "user", "content": "Run tests"},
                {"role": "assistant", "content": "", "tool_calls": [_tc("e1", "Bash", {"cmd": "pytest"})]},
                {"role": "tool", "tool_call_id": "e1", "content": "exit_code=1\nAssertionError: missing fixture"},
            ],
            tools,
            meta,
            {},
            "u",
            {},
            backend,
        )
        self.assertEqual(r2["model_used"], "brain")
        self.assertEqual(r2["content"], "Planner took over.")
        self.assertEqual(calls, ["brain", "worker", "worker", "brain"])


if __name__ == "__main__":
    unittest.main()
