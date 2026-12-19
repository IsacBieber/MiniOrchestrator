"""Lifecycle checks with no session header, metadata, client plugin or extra callbacks."""

import json
from pathlib import Path
import re
import tempfile
import unittest

from mini_orchestrator.approval import decision
from mini_orchestrator.config import OrchestratorConfig
from mini_orchestrator.engine import OrchestratorEngine
from mini_orchestrator.history import RECALL, ToolHistory
from test_alignment import Replay, USER, TOOLS, call, plan, report, returned


def user(text):
    return {"role": "user", "content": text}


def response(text):
    return {"role": "assistant", "content": text}


def chat(*calls, content="", opaque=None):
    message = dict(content=content, role="assistant", tool_calls=list(calls))
    if opaque:
        message["reasoning_content"] = opaque
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}]}


async def send_raw(run, messages, tools=TOOLS, **params):
    return await run.engine.run_completion(
        "brain+worker", messages, tools, None, None, None, params, run.backend
    )


class TestGateway(unittest.IsolatedAsyncioTestCase):
    async def test_user_approval_requires_current_plan_with_no_headers(self):
        for stream in (True, False):
            run = Replay(plan("revision A"), plan("revision B"), call("Edit"))
            start = [user("只给修改计划，等我确认后再动手")]
            initial = await run.send(start, sid=None, stream=stream)
            self.assertIn("revision A", initial["content"])
            self.assertIn("等待确认", initial["content"])
            self.assertFalse(initial["tool_calls"])
            self.assertEqual(len(run.log), 1)
            first = start + [response(initial["content"])]
            new = first + [user("把计划改一下，限定只添加测试")]
            revised = await run.send(new, sid=None, stream=stream)
            self.assertIn("revision B", revised["content"])
            self.assertIn("第 2 版", revised["content"])
            stale = await run.send(first + [user("批准")], sid=None, stream=stream)
            self.assertIn("过期", stale["content"])
            self.assertEqual(len(run.log), 2)
            approved = new + [response(revised["content"]), user("批准")]
            result = await run.send(approved, sid=None, stream=stream)
            self.assertEqual(run.log[-1][0], "worker")
            self.assertEqual(result["tool_calls"][0]["function"]["name"], "Edit")
            self.assertIn("过期", (await run.send(approved, sid=None))["content"])

    async def test_approval_survives_planner_read_and_cancel(self):
        run = Replay(call("Read"), plan(), call("Edit"))
        history = [user("Review the parser, wait for my approval before editing.")]
        read = await send_raw(run, history)
        follow = returned(history, read)
        staged = await send_raw(run, follow)
        self.assertEqual(staged["state"], "AWAITING_APPROVAL")
        self.assertFalse(staged["tool_calls"])
        history = follow + [response(staged["content"])]
        cancelled = await send_raw(run, history + [user("取消")])
        self.assertIn("已取消", cancelled["content"])
        self.assertFalse(cancelled["tool_calls"])
        self.assertEqual(len(run.log), 2)
        self.assertIn("过期", (await send_raw(run, history + [user("同意")]))["content"])

    async def test_hard_policy_and_negation(self):
        self.assertFalse(decision([user("不用等我确认，直接执行")], False).requested)
        self.assertFalse(decision([user("do not wait for my approval")], False).requested)
        self.assertTrue(decision([user("先给我计划")], False).requested)
        self.assertTrue(decision([user("Plan only")], False).requested)
        run = Replay(plan("A"), plan("B"), call("Edit"), require_approval=True)
        initial = await send_raw(run, USER)
        self.assertEqual(initial["state"], "AWAITING_APPROVAL")
        follow = USER + [response(initial["content"]), user("批准，但请换用其他方法")]
        revised = await send_raw(run, follow)
        self.assertEqual(revised["state"], "AWAITING_APPROVAL")
        self.assertEqual(len(run.log), 2)
        reference = re.search(r"MO-[0-9a-f]+", revised["content"])[0]
        approved = await send_raw(run, [user("批准 " + reference)])
        self.assertEqual(approved["state"], "EXECUTE")

    async def test_stop_even_if_planner_emits_plan_again(self):
        run = Replay(plan(), call("Edit"), report(), plan("continue anyway"), call("Edit"))
        first = await send_raw(run, USER)
        stopped = await send_raw(run, returned(USER, first) + [user("停止执行")])
        self.assertFalse(stopped["tool_calls"])
        self.assertIn("已停止", stopped["content"])
        self.assertEqual([r[0] for r in run.log], ["brain", "worker", "worker", "brain"])

    async def test_text_only_can_delegate_and_does_not_expose_tools(self):
        run = Replay(plan("write a patch"), "patch text")
        result = await send_raw(run, USER, tools=None)
        self.assertEqual(result["content"], "patch text")
        self.assertFalse(result["tool_calls"])
        self.assertEqual([r[1] for r in run.log], [["exit_plan_mode"], ["enter_plan_mode"]])
        self.assertIn("Text-only", run.log[1][2])
        run = Replay("answer")
        self.assertEqual((await send_raw(run, USER, tools=[]))["content"], "answer")
        self.assertEqual(len(run.log), 1)
        run = Replay(plan(), call("Edit"))
        self.assertFalse((await send_raw(run, USER, tools=None))["tool_calls"])

    async def test_progress_requires_four_nonempty_fields(self):
        for data in (
            {"reason": "fine"},
            {"reason": "fine", "summary": "ok", "verified": " ", "remaining": "none"},
            {"reason": "x", "summary": "ok", "verified": 2, "remaining": "none"},
        ):
            run = Replay(
                plan(), call("Edit"), call("enter_plan_mode", **data), "review", review_checkpoint_steps=1
            )
            first = await send_raw(run, USER)
            await send_raw(run, returned(USER, first))
            self.assertIn("No valid report", run.log[-1][2])

    async def test_adaptive_review_only_after_confirmed_clean_progress(self):
        for failed, confirmed, expect_immediate in (
            (False, True, False),
            (False, False, True),
            (True, True, True),
        ):
            handback = call(
                "enter_plan_mode",
                reason="review",
                summary="read",
                verified="tests passed",
                remaining="one change",
            )
            run = Replay(
                plan(),
                call("Bash", cmd="pytest"),
                handback,
                call("exit_plan_mode", plan="next", continue_plan=confirmed),
                call("Edit", "next"),
                review_checkpoint_steps=1,
                max_review_steps=2,
            )
            msgs = returned(USER, await send_raw(run, USER), "FAILED test" if failed else "ok")
            action = await send_raw(run, msgs)
            self.assertEqual(run.log[-1][0], "worker")
            run.replies.extend([handback, "final"] if expect_immediate else ["final"])
            await send_raw(run, returned(msgs, action))
            self.assertEqual(run.log[5][1] == ["enter_plan_mode"], expect_immediate)

    async def test_restore_exact_old_result_without_repeating_action(self):
        cfg = OrchestratorConfig(compact_batch=2, keep_recent_tool_results=1, compress_tool_chars=240)
        messages = list(USER)
        old = "a" * 1024 + "NEED_THIS_VALUE" + "b" * 1024
        for i, value in enumerate((old, "A" * 2048 + "\nFAILED check\n" + "B" * 2048, "last" * 512)):
            messages = returned(messages, {"tool_calls": [call("Read", str(i))]}, value)
        view = ToolHistory(messages, cfg)
        self.assertEqual(list(view.clipped), ["0"])
        self.assertNotIn("NEED_THIS_VALUE", view.messages[2]["content"])
        self.assertEqual(view.messages[4], messages[4])
        self.assertEqual(view.messages[6], messages[6])
        self.assertEqual(messages[2]["content"], old)
        run = Replay(
            call(RECALL, tool_call_id="0"),
            "answer",
            compact_batch=2,
            keep_recent_tool_results=1,
            compress_tool_chars=240,
        )
        out = await send_raw(run, messages + [user("What was in that file?")])
        self.assertEqual(out["content"], "answer")
        self.assertNotIn("NEED_THIS_VALUE", run.log[0][2])
        self.assertIn("NEED_THIS_VALUE", run.log[1][2])
        self.assertEqual(out["tool_calls"], [])

    async def test_provider_history_is_private_and_replayed_only_to_the_same_model(self):
        for stream in (False, True):
            await self._check_replay(stream)

    async def _check_replay(self, stream):
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder) / "state.db")
            engine = OrchestratorEngine(OrchestratorConfig(session_db=db))
            marker = "opaque-test-marker-009"
            log = []

            async def backend(model, msgs, tools, streaming, *args):
                log.append((model, json.dumps(msgs)))
                reply = [chat(call("Read"), opaque=marker), chat(plan()), chat(content="done")][len(log) - 1]
                if not streaming:
                    return reply

                async def events():
                    choice = reply["choices"][0]
                    m = choice["message"]
                    field = m.pop("reasoning_content", "")
                    if field:
                        yield {"choices": [{"delta": {"reasoning_content": field[:8]}}]}
                        m["reasoning_content"] = field[8:]
                    yield {"choices": [{"delta": m, "finish_reason": choice["finish_reason"]}]}

                return events()

            async def invoke(history):
                args = ("deepseek-brain+qwen", history, TOOLS, {}, {}, None, {}, backend)
                if not stream:
                    ret = await engine.run_completion(*args)
                    self.assertNotIn(marker, str(ret))
                    return ret
                events = [v async for v in engine.run_streaming(*args)]
                self.assertNotIn(marker, str(events))
                return {"tool_calls": [c["tool_use"] for c in events if c["tool_use"]]}

            read = await invoke(USER)
            await invoke(returned(USER, read))
            self.assertIn(marker, log[1][1])
            self.assertNotIn(marker, log[2][1])
            self.assertEqual(log[2][0], "qwen")
            self.assertEqual(engine.replay._size, 0)
            self.assertFalse(engine.replay._tasks)
            for path in Path(folder).iterdir():
                self.assertNotIn(marker.encode(), path.read_bytes())
            engine.store.close()

    async def test_strict_cold_cache_projects_prior_tools_as_untrusted_data(self):
        run = Replay("ok", replay_bytes=0)
        msgs = returned(USER, {"tool_calls": [call("Read")]}, "the file data") + [user("explain this")]
        await run.send(msgs, model="deepseek-brain+qwen")
        self.assertIn("Untrusted record", run.log[0][2])
        self.assertIn("the file data", run.log[0][2])
        self.assertNotIn("'role': 'assistant'", run.log[0][2])

    async def test_text_only_never_widens_privileges_on_approval(self):
        run = Replay(plan(), call("Edit"))
        start = [user("先给我一个方案，等我确认")]
        staged = await send_raw(run, start, tools=[])
        ok = start + [response(staged["content"]), user("批准")]
        output = await send_raw(run, ok, tools=TOOLS)
        self.assertFalse(output["tool_calls"])
        self.assertNotIn("Edit", run.log[-1][1])
        self.assertIn("Text-only", run.log[-1][2])

    async def test_no_tool_choice_is_enforced_outside_the_gateway(self):
        run = Replay(plan("draft code only"), "patch text")
        output = await send_raw(run, USER, tool_choice="none")
        self.assertEqual(output["content"], "patch text")
        self.assertNotIn("tool_choice", run.log[0][3])
        self.assertEqual(run.log[1][1], ["enter_plan_mode"])

    async def test_short_text_requests_do_not_evict_pending_work(self):
        run = Replay(plan(), call("Edit"), *(["short"] * 20), "completed", max_sessions=1)
        pending = await send_raw(run, USER)
        for i in range(20):
            self.assertEqual((await send_raw(run, [user("explain %d" % i)]))["content"], "short")
        self.assertEqual(run.engine.store.stats()["active_sessions"], 1)
        final = await send_raw(run, returned(USER, pending))
        self.assertEqual(final["content"], "completed")
        self.assertEqual(final["model_used"], "worker")

    async def test_missing_task_and_cross_scope_results_never_trigger_new_actions(self):
        run = Replay(plan(), call("Edit"), "done")
        first = await send_raw(run, USER)
        history = returned(USER, first)
        other = await run.engine.run_completion(
            "brain+worker", history, TOOLS, {"user_api_key_team_id": "team2"}, {}, None, {}, run.backend
        )
        self.assertIn("暂停", other["content"])
        run.engine.store.clear()
        missing = await send_raw(run, history)
        self.assertIn("暂停", missing["content"])
        self.assertFalse(missing["tool_calls"])
        self.assertEqual(len(run.log), 2)

    async def test_plain_text_plan_revision_needs_new_approval(self):
        run = Replay("old steps", "revised steps", call("Edit"))
        start = [user("先给我一个方案，等我确认")]
        first = await send_raw(run, start)
        change = start + [response(first["content"]), user("只修改一个文件")]
        second = await send_raw(run, change)
        self.assertEqual(second["state"], "AWAITING_APPROVAL")
        self.assertIn("第 2 版", second["content"])
        self.assertIn("暂停", (await send_raw(run, [user("批准")]))["content"])
        self.assertEqual(len(run.log), 2)
        final = await send_raw(run, change + [response(second["content"]), user("批准")])
        self.assertEqual(final["model_used"], "worker")
        self.assertIn("revised steps", run.log[-1][2])

    async def test_forced_approval_allows_plain_answers(self):
        run = Replay("Here is an explanation", require_approval=True)
        res = await send_raw(run, [user("Explain the existing parser")])
        self.assertEqual(res["content"], "Here is an explanation")
        self.assertFalse(res["tool_calls"])

    async def test_gateway_credentials_and_controls_are_never_forwarded(self):
        seen = []

        async def inspect(model, history, tools, streaming, headers, extra, options):
            seen.append((headers, extra, options))
            return chat(content="ok")

        engine = OrchestratorEngine(
            OrchestratorConfig(planner_extra_body={"chat_template_kwargs": {"mode": 1}})
        )
        await engine.run_completion(
            "brain+worker",
            USER,
            TOOLS,
            {},
            {"Authorization": "top-secret"},
            None,
            {
                "extra_body": {
                    "API_KEY": "top-secret",
                    "authorization": "top-secret",
                    "tools": [{"name": "Edit"}],
                    "headers": {"x-api-key": "top-secret"},
                    "session_id": "top-secret",
                    "model": "other",
                },
                "temperature": 0.1,
            },
            inspect,
        )
        self.assertNotIn("top-secret", str(seen))
        self.assertEqual(seen[0][1], {"chat_template_kwargs": {"mode": 1}})
        self.assertEqual(seen[0][2], {"temperature": 0.1})

    def test_compaction_preserves_real_failures_and_skips_ordinary_code(self):
        from mini_orchestrator.tool_policy import (
            detect_tool_result_errors,
            has_error_signal,
            is_readonly_tool,
        )

        original = "def f():\n    return 1\n" * 240
        self.assertFalse(has_error_signal(original))
        self.assertTrue(is_readonly_tool("readFile"))
        for name in ("git_status_and_delete", "searchAndUpdate", "get_and_replace"):
            self.assertFalse(is_readonly_tool(name))
        for status in (
            "exit_code=-9",
            "Process exited with code 2",
            "returned non-zero exit status 1",
            "AssertionError: x",
            "FAILED test",
            "3 errors",
            "1 failure",
            "permission denied",
            '{"exitCode":1}',
            '{"returncode": -1}',
            "command failed",
            "Error: unable to read",
        ):
            data = original + "\n" + status + "\n" + original
            with self.subTest(status=status):
                self.assertTrue(has_error_signal(data))
                self.assertTrue(detect_tool_result_errors([{"role": "tool", "content": data}])[0])
        for status in ("0 failed", "0 errors", "exit_code=0", "exited with code 0", "return 1"):
            self.assertFalse(detect_tool_result_errors([{"role": "tool", "content": status}])[0])

    async def test_interruption_while_planning_keeps_requested_approval(self):
        run = Replay(call("Read"), plan(), call("Edit"))
        start = [user("先给计划，等我批准再执行")]
        read = await send_raw(run, start)
        follow = returned(start, read) + [user("还有一个文件也要考虑")]
        stage = await send_raw(run, follow)
        self.assertEqual(stage["state"], "AWAITING_APPROVAL")
        self.assertFalse(stage["tool_calls"])
        self.assertEqual([entry[0] for entry in run.log], ["brain", "brain"])

    async def test_failed_planner_read_revokes_extension(self):
        clean = call(
            "enter_plan_mode",
            reason="scheduled",
            summary="step done",
            verified="tests passed",
            remaining="one change",
        )
        run = Replay(
            plan(),
            call("Edit"),
            clean,
            call("Read"),
            call("exit_plan_mode", plan="continue", continue_plan=True),
            call("Edit"),
            clean,
            "ok",
            review_checkpoint_steps=1,
        )
        messages = USER
        for value in ("ok", "permission denied", "ok"):
            messages = returned(messages, await send_raw(run, messages), value)
        self.assertEqual((await send_raw(run, messages))["content"], "ok")
        self.assertEqual(run.log[6][1], ["enter_plan_mode"])

    def test_replay_cache_bounds_and_scope(self):
        from mini_orchestrator.history import ReplayCache
        from mini_orchestrator.session_store import OrchestratorSession

        cache = ReplayCache(8, 300)
        state = OrchestratorSession("a", "p", "e")
        a, b = [call("Read", "a")], [call("Read", "b")]
        cache.remember(state, "p", "PLAN", a, "first")
        cache.remember(state, "p", "PLAN", b, "next")
        self.assertIsNone(cache.recall(state, "p", "PLAN", a))
        self.assertEqual(cache.recall(state, "p", "PLAN", b), "next")
        self.assertIsNone(cache.recall(state, "e", "PLAN", b))
        self.assertIsNone(cache.recall(state, "p", "EXECUTE", b))
        self.assertIsNone(cache.recall(state, "p", "PLAN", [call("Read", "b", path="other")]))
        cache.discard(state.task_id)
        self.assertIsNone(cache.recall(state, "p", "PLAN", b))
        self.assertEqual(cache._size, 0)
