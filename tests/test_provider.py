"""Tests for LiteLLM CustomLLM adapter (MiniOrchestratorHandler)."""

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
from mini_orchestrator.provider import MiniOrchestratorHandler, handler, _extract_call_context  # noqa: E402
from mini_orchestrator.tool_policy import VIRTUAL_EXIT_PLAN  # noqa: E402


class TestLiteLLMProviderAdapter(unittest.IsolatedAsyncioTestCase):
    def test_proxy_identity_metadata_and_request_headers_are_normalized(self) -> None:
        context = {"optional_params": {"user": "untrusted"},
                   "litellm_params": {
                       "metadata": {"user_api_key_end_user_id": "end-user",
                                    "requester_metadata": {"conversation_id": "conversation"}},
                       "proxy_server_request": {"headers": {"X-Session-Id": "sid", "Authorization": "secret"},
                                                "body": {"user": "body-user"}}}}
        _, metadata, headers, user, params = _extract_call_context(context)
        self.assertEqual(user, "end-user")
        self.assertEqual(metadata["conversation_id"], "conversation")
        self.assertEqual(headers, {"x-session-id": "sid"})
        self.assertNotIn("secret", str(params))
        context = {"litellm_params": {"proxy_server_request": {"body": {"metadata": {"user_id": "alice"}}}}}
        self.assertEqual(_extract_call_context(context)[3], "alice")

    def test_module_exports_handler_singleton(self) -> None:
        self.assertIsInstance(handler, MiniOrchestratorHandler)

    async def test_acompletion_and_astreaming_via_optional_params(self) -> None:
        recorded: List[Dict[str, Any]] = []

        async def mock_backend(model, messages, tools, stream, headers, extra_body, passthrough) -> Any:
            recorded.append({"model": model, "stream": stream, "passthrough": passthrough, "headers": headers})
            if not stream:
                if model == "deepseek-brain":
                    return {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "vp1",
                                            "type": "function",
                                            "function": {
                                                "name": VIRTUAL_EXIT_PLAN,
                                                "arguments": json.dumps({"plan": "Edit main.py"}),
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                    }
                return {
                    "choices": [{"message": {"role": "assistant", "content": "Done by qwen"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 6},
                }

            async def _gen() -> AsyncIterator[Dict[str, Any]]:
                yield {"choices": [{"delta": {"content": "Hello from "}, "finish_reason": None}]}
                yield {"choices": [{"delta": {"content": model}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

            return _gen()

        cfg = OrchestratorConfig(presets={"orchestrator": ("deepseek-brain", "qwen-worker")})
        custom = MiniOrchestratorHandler(config=cfg, backend_call=mock_backend)

        tools = [{"type": "function", "function": {"name": "Edit", "parameters": {"type": "object", "properties": {}}}}]
        resp = await custom.acompletion(
            model="mini_orchestrator/orchestrator",
            messages=[{"role": "user", "content": "Update main.py"}],
            optional_params={
                "tools": tools,
                "temperature": 0.1,
                "metadata": {"session_id": "prov-1"},
                "user": "alice",
            },
        )
        self.assertEqual([r["model"] for r in recorded], ["deepseek-brain", "qwen-worker"])
        self.assertEqual(recorded[0]["passthrough"]["temperature"], 0.1)
        self.assertEqual(resp["choices"][0]["message"]["content"], "Done by qwen")
        self.assertEqual(resp["usage"]["total_tokens"], 40)

        # Streaming test (plain Q&A without tools)
        streamed: List[Dict[str, Any]] = []
        async for chunk in custom.astreaming(
            model="mini_orchestrator/orchestrator",
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={"user": "alice"},
        ):
            streamed.append(chunk)

        self.assertTrue(streamed[-1]["is_finished"])
        self.assertEqual("".join(c["text"] for c in streamed), "Hello from deepseek-brain")

    async def test_sync_streaming_is_incremental_inside_running_loop(self) -> None:
        events = []

        async def backend(*args):
            async def gen():
                for piece in ("a", "b"):
                    events.append(piece)
                    yield {"choices": [{"delta": {"content": piece}}]}

            return gen()

        custom = MiniOrchestratorHandler(config=OrchestratorConfig(), backend_call=backend)
        it = custom.streaming("brain+worker", [{"role": "user", "content": "Hi"}])
        self.assertEqual(next(it)["text"], "a")
        self.assertEqual(events, ["a"])
        self.assertEqual(next(it)["text"], "b")
        self.assertTrue(next(it)["is_finished"])
        it.close()

    def test_sync_completion_and_streaming_wrappers(self) -> None:
        async def mock_backend(model, messages, tools, stream, headers, extra_body, passthrough) -> Any:
            if not stream:
                return {
                    "choices": [{"message": {"role": "assistant", "content": "Sync OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2},
                }

            async def _gen() -> AsyncIterator[Dict[str, Any]]:
                yield {"choices": [{"delta": {"content": "SyncStream"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

            return _gen()

        cfg = OrchestratorConfig(presets={"orchestrator": ("brain", "worker")})
        custom = MiniOrchestratorHandler(config=cfg, backend_call=mock_backend)
        resp = custom.completion(model="orchestrator", messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(resp["choices"][0]["message"]["content"], "Sync OK")

        chunks = list(custom.streaming(model="orchestrator", messages=[{"role": "user", "content": "hi"}]))
        self.assertEqual("".join(c["text"] for c in chunks), "SyncStream")
        self.assertTrue(chunks[-1]["is_finished"])


if __name__ == "__main__":
    unittest.main()
