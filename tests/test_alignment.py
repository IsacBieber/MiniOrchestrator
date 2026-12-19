"""Replay the hand-off protocol using only public, synthetic tool messages."""

import asyncio
import json
import os
import tempfile
import unittest

from mini_orchestrator.config import OrchestratorConfig
from mini_orchestrator.engine import OrchestratorEngine
from mini_orchestrator.session_store import derive_session_id


TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("Read", "Edit", "Bash")
]
USER = [{"role": "user", "content": "Fix the parser"}]


def call(name, cid="c", **args):
    return {"type": "function", "id": cid, "function": {"name": name, "arguments": json.dumps(args)}}


def plan(text="PLAN-A"):
    return call("exit_plan_mode", plan=text, stop_conditions="missing interface")


def report():
    return call(
        "enter_plan_mode",
        reason="needs review",
        summary="edited parser",
        verified="check A failed",
        remaining="check B",
    )


def returned(messages, result, text="ok"):
    return (
        messages
        + [{"role": "assistant", "content": "", "tool_calls": result["tool_calls"]}]
        + [{"role": "tool", "tool_call_id": tc["id"], "content": text} for tc in result["tool_calls"]]
    )


class Replay:
    def __init__(self, *replies, **config):
        self.engine = OrchestratorEngine(OrchestratorConfig(**config))
        self.replies = list(replies)
        self.log = []

    async def backend(self, model, msgs, tools, stream, headers, extra, options):
        self.log.append((model, [t["function"]["name"] for t in tools], str(msgs), options, headers))
        result = self.replies.pop(0)
        if callable(result):
            result = await result()
        calls = [] if isinstance(result, str) else result if isinstance(result, list) else [result]
        text = result if isinstance(result, str) else ""
        end = "tool_calls" if calls else "stop"
        if not stream:
            return {"choices": [{"message": {"content": text, "tool_calls": calls}, "finish_reason": end}]}

        async def chunks():
            if text:
                yield {"choices": [{"delta": {"content": text}}]}
            # Interleave tools. Split the function name as well as its JSON arguments.
            for part in (0, 1):
                for i, c in enumerate(calls):
                    fn = c["function"]
                    split = slice(None, 2) if not part else slice(2, None)
                    frag = {"index": i, "function": {k: v[split] for k, v in fn.items()}}
                    if not part:
                        frag["id"] = c["id"]
                    yield {"choices": [{"delta": {"tool_calls": [frag]}}]}
            yield {"choices": [{"delta": {}, "finish_reason": end}]}

        return chunks()

    async def send(self, messages=USER, sid="session", stream=False, model="brain+worker", **params):
        args = (
            model,
            messages,
            TOOLS,
            {"session_id": sid} if sid else {},
            {"Authorization": "secret"},
            "alice",
            params,
            self.backend,
        )
        if not stream:
            return await self.engine.run_completion(*args)
        chunks = [c async for c in self.engine.run_streaming(*args)]
        tools = {}
        for ch in chunks:
            part = ch.get("tool_use")
            if part:
                tc = tools.setdefault(
                    part["index"],
                    {"id": part["id"], "type": "function", "function": {"name": "", "arguments": ""}},
                )
                for k, v in part["function"].items():
                    tc["function"][k] += v or ""
        return {
            "content": "".join(c["text"] for c in chunks),
            "tool_calls": list(tools.values()),
            "finish_reason": chunks[-1]["finish_reason"],
        }


class TestAlignment(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_report_survives_planner_reads_and_is_replaced(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                run = Replay(
                    plan(),
                    call("Edit"),
                    report(),
                    call("Read", "r"),
                    plan("NEXT-STEP"),
                    call("Bash", "test", cmd="pytest"),
                    report(),
                    "verified",
                    review_checkpoint_steps=1,
                )
                first = await run.send(stream=stream)
                msgs = returned(USER, first)
                read = await run.send(msgs, stream=stream)
                self.assertEqual(run.log[2][0:2], ("worker", ["enter_plan_mode"]))
                self.assertIn("Scheduled review", run.log[2][2])
                self.assertEqual(run.log[2][3]["tool_choice"], "required")
                self.assertEqual(read["tool_calls"][0]["function"]["name"], "Read")
                msgs = returned(msgs, read)
                test = await run.send(msgs, stream=stream)
                for idx in (3, 4):
                    self.assertEqual(run.log[idx][0], "brain")
                    for evidence in ("PLAN-A", "edited parser", "check A failed", "check B"):
                        self.assertIn(evidence, run.log[idx][2])
                self.assertNotIn("PLAN-A", run.log[5][2])
                self.assertIn("NEXT-STEP", run.log[5][2])
                self.assertEqual((await run.send(returned(msgs, test), stream=stream))["content"], "verified")
                self.assertTrue(all("Authorization" not in c[4] for c in run.log))

    async def test_interruption_blocks_unexpected_actions_and_preserves_evidence(self):
        for bad_reply in ("private progress note", call("Edit"), [call("Edit"), report()]):
            for stream in (False, True):
                run = Replay(plan(), call("Edit"), bad_reply, "stopped", "fresh")
                first = await run.send(stream=stream)
                msgs = returned(USER, first, "file changed") + [{"role": "user", "content": "Stop writing"}]
                out = await run.send(msgs, stream=stream)
                self.assertEqual(run.log[2][1], ["enter_plan_mode"])
                self.assertIn("interrupted", run.log[2][2])
                self.assertIn("No valid report", run.log[3][2])
                self.assertIn("file changed", run.log[3][2])
                self.assertIn("PLAN-A", run.log[3][2])
                self.assertIn("Stop writing", run.log[3][2])
                self.assertEqual((out["content"], out["tool_calls"]), ("stopped", []))
                await run.send()
                self.assertNotIn("PLAN-A", run.log[-1][2])

    async def test_same_check_with_different_failures_and_intermediate_edit(self):
        run = Replay(
            plan(),
            call("Bash", "t1", cmd="pytest auth"),
            call("Edit", "e"),
            call("Bash", "t2", cmd="pytest auth"),
            report(),
            "reviewed",
        )
        msgs = USER
        for result in ("FAILED expected 1", "ok", "FAILED expected 2"):
            msgs = returned(msgs, await run.send(msgs), result)
        final = await run.send(msgs)
        self.assertEqual(final["content"], "reviewed")
        self.assertIn("same verification failed 2 times", run.log[-2][2])
        self.assertEqual(run.log[-2][1], ["enter_plan_mode"])

    async def test_handoff_repair_in_one_request_and_legacy_name(self):
        for stream in (False, True):
            run = Replay(
                plan(), call("escalate_to_planner", reason="api changed"), plan("fixed"), call("Edit")
            )
            out = await run.send(stream=stream)
            self.assertEqual([s[0] for s in run.log], ["brain", "worker", "brain", "worker"])
            self.assertIn("api changed", run.log[2][2])
            self.assertEqual(out["tool_calls"], [call("Edit")])
            self.assertEqual(out["content"], "")

    async def test_limits_pause_and_preserve_the_latest_plan_without_expanding_permissions(self):
        for cap in ("max_internal_handoffs", "max_turn_handoffs"):
            for stream in (False, True):
                run = Replay(plan(), report(), plan("updated"), "paused", **{cap: 2})
                out = await run.send(stream=stream)
                self.assertIn("交接次数上限", out["content"])
                self.assertFalse(out["tool_calls"])
                await run.send([{"role": "user", "content": "Show current status"}])
                self.assertEqual(run.log[-1][1], ["Read", "exit_plan_mode"])
                self.assertIn("updated", run.log[-1][2])

    async def test_read_only_and_invalid_control_calls_fail_closed(self):
        for action in (call("Edit"), call("Invisible"), report(), plan(" "), [plan(), call("Edit")]):
            for stream in (False, True):
                run = Replay(action)
                out = await run.send(stream=stream)
                self.assertEqual(out["tool_calls"], [])
                self.assertIn("暂停", out["content"])
                self.assertEqual(len(run.log), 1)

    async def test_parallel_fragmented_tools_and_replay(self):
        actions = [call("Edit", "e", filename="x.py"), call("Bash", "b", cmd="pytest")]
        run = Replay(plan(), actions, "done")
        out = await run.send(stream=True)
        self.assertEqual(out["tool_calls"], actions)
        history = returned(USER, out)
        partial = await run.send(history[:-1])
        self.assertIn("暂停", partial["content"])
        self.assertEqual((await run.send(history))["content"], "done")
        self.assertIn("暂停", (await run.send(history))["content"])
        self.assertEqual(len(run.log), 3)

    async def test_same_opener_and_backend_id_do_not_merge_sessions(self):
        run = Replay(plan("first"), call("Edit"), plan("second"), call("Edit"), "a", "b")
        a = await run.send(sid=None)
        b = await run.send(sid=None, stream=True)
        self.assertNotEqual(a["tool_calls"][0]["id"], b["tool_calls"][0]["id"])
        for result, expected in ((a, "first"), (b, "second")):
            await run.send(returned(USER, result), sid=None)
            self.assertIn(expected, run.log[-1][2])

    async def test_client_plan_mode_names_do_not_disable_or_leak_into_handoff(self):
        run = Replay(plan(), call("Edit"))
        native_tools = TOOLS + [call("exit_plan_mode"), call("enter_plan_mode")]
        out = await run.engine.run_completion(
            "brain+worker", USER, native_tools, {"session_id": "s"}, {}, None, {}, run.backend
        )
        self.assertEqual(run.log[0][1], ["Read", "exit_plan_mode"])
        self.assertEqual(run.log[1][1], ["Read", "Edit", "Bash", "enter_plan_mode"])
        self.assertEqual(out["tool_calls"], [call("Edit")])

    async def test_same_model_and_settings_bypass_handoff(self):
        run = Replay(call("Edit"))
        await run.send(model="m+m")
        self.assertEqual(run.log[0][1], ["Read", "Edit", "Bash"])
        run = Replay(plan(), "done", planner_extra_body={"reasoning_effort": "high"})
        await run.send(model="m+m")
        self.assertEqual(len(run.log), 2)
        self.assertIn("PLAN-A", run.log[1][2])

    async def test_interrupt_supersedes_inflight_action_across_two_stores(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def slow_edit():
            started.set()
            await release.wait()
            return call("Edit")

        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "state.sqlite")
            first = Replay(plan(), slow_edit, session_db=db)
            second = Replay(report(), "cancelled", session_db=db)
            try:
                pending = asyncio.create_task(first.send())
                await asyncio.wait_for(started.wait(), 2)
                stop = await second.send([{"role": "user", "content": "cancel"}])
                self.assertEqual(stop["content"], "cancelled")
                self.assertEqual(second.log[0][1], ["enter_plan_mode"])
                release.set()
                stale = await pending
                self.assertEqual(stale["tool_calls"], [])
                self.assertIn("取代", stale["content"])
            finally:
                release.set()
                first.engine.store.close()
                second.engine.store.close()

    async def test_interrupted_before_the_tool_returns_does_not_claim_success(self):
        run = Replay(plan(), call("Edit"), report(), "waiting")
        first = await run.send(sid=None)
        history = USER + [
            {"role": "assistant", "tool_calls": first["tool_calls"]},
            {"role": "user", "content": "pause"},
        ]
        await run.send(history, sid=None)
        self.assertEqual(run.log[2][1], ["enter_plan_mode"])
        for record in run.log[2:]:
            self.assertIn("Execution status unknown", record[2])
        self.assertEqual(len(history), 3)

    async def test_retry_after_model_disconnect_resumes_review_once(self):
        async def disconnect():
            raise ConnectionError("mock model disconnected")

        for sid in (None, "session"):
            run = Replay(plan(), call("Edit"), report(), disconnect, "reviewed", review_checkpoint_steps=1)
            first = await run.send(sid=sid)
            msgs = returned(USER, first)
            with self.assertRaises(ConnectionError):
                await run.send(msgs, sid=sid)
            self.assertEqual((await run.send(msgs, sid=sid))["content"], "reviewed")
            self.assertEqual([x[0] for x in run.log], ["brain", "worker", "worker", "brain", "brain"])
            self.assertIn("check A failed", run.log[-1][2])
            self.assertIn("暂停", (await run.send(msgs, sid=sid))["content"])

    async def test_old_results_cannot_satisfy_a_new_call_with_the_same_backend_id(self):
        run = Replay(plan(), call("Edit"), call("Edit"), "done")
        first = await run.send()
        old = returned(USER, first)
        second = await run.send(old)
        self.assertNotEqual(second["tool_calls"][0]["id"], first["tool_calls"][0]["id"])
        self.assertIn("暂停", (await run.send(old))["content"])
        self.assertEqual((await run.send(returned(old, second)))["content"], "done")

    def test_explicit_identity_scoping(self):
        def key(auth, team):
            return derive_session_id(
                USER,
                "p+e",
                {"session_id": "s", "user_api_key_team_id": team},
                {"authorization": auth},
                "same-user",
            )

        self.assertNotEqual(key("a", "t"), key("b", "t"))
        self.assertNotEqual(key("a", "t"), key("a", "z"))
