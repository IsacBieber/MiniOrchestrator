"""Gateway-only tool execution from an ordinary text request, no client tool loop."""

import asyncio
import unittest

from mini_orchestrator.config import OrchestratorConfig
from mini_orchestrator.engine import OrchestratorEngine
from mini_orchestrator.gateway_tools import GatewayTool, ToolResult
from test_alignment import Replay, USER, TOOLS, call, plan, report


def make_run(*replies, callback=None, **cfg):
    run = Replay(*replies)
    run.trace = []
    run.files = {"parser": "v1"}

    async def read(ctx, args):
        run.trace.append(("read", ctx, args))
        return ToolResult(run.files["parser"])

    async def write(ctx, args):
        run.trace.append(("edit", ctx, args))
        run.files["parser"] = args["text"]
        return ToolResult("Stored " + run.files["parser"])

    # The write adapter deliberately has a read-looking name to verify that
    # name heuristics never confer PLAN access to a server-side operation.
    run.engine = OrchestratorEngine(
        OrchestratorConfig(**cfg),
        gateway_tools=(
            GatewayTool("inspect_fixture", "Read test fixture", {"type": "object"}, read, read_only=True),
            GatewayTool("get_and_replace", "Change test fixture", {"type": "object"}, callback or write),
        ),
    )
    return run


async def send(run, messages=USER, tools=None, stream=False, sid=None, **params):
    args = (
        "deepseek-brain+qwen-worker",
        messages,
        tools,
        {"session_id": sid} if sid else None,
        None,
        None,
        params,
        run.backend,
    )
    if stream:
        chunks = [c async for c in run.engine.run_streaming(*args)]
        assert all(not c["tool_use"] for c in chunks)
        return "".join(c["text"] for c in chunks)
    result = await run.engine.run_completion(*args)
    assert not result["tool_calls"]
    return result["content"]


class TestManaged(unittest.IsolatedAsyncioTestCase):
    async def test_single_request_read_plan_change_check_report_and_finish(self):
        for streaming in (False, True):
            done = call(
                "enter_plan_mode",
                reason="scheduled",
                summary="updated parser",
                verified="v2 read back",
                remaining="none",
            )
            run = make_run(
                call("inspect_fixture"),
                plan("change the parser"),
                call("get_and_replace", text="v2"),
                call("inspect_fixture"),
                done,
                "verified",
                review_checkpoint_steps=2,
            )
            self.assertEqual(await send(run, stream=streaming), "verified")
            self.assertEqual([item[0] for item in run.trace], ["read", "edit", "read"])
            self.assertEqual([item[1].phase for item in run.trace], ["PLAN", "EXECUTE", "EXECUTE"])
            self.assertEqual(len({item[1].task_id for item in run.trace}), 1)
            self.assertEqual(len({item[1].call_id for item in run.trace}), 3)
            self.assertEqual(run.files["parser"], "v2")
            self.assertIn("v1", run.log[1][2])
            self.assertNotIn("get_and_replace", run.log[0][1])
            self.assertIn("Stored v2", run.log[3][2])
            self.assertEqual(run.log[-2][1], ["enter_plan_mode"])
            self.assertIn("updated parser", run.log[-1][2])
            self.assertEqual(run.engine.store.stats()["active_sessions"], 0)

    async def test_planner_and_forced_reports_cannot_use_managed_writes(self):
        run = make_run(call("get_and_replace", text="unauthorized"))
        self.assertIn("暂停", await send(run))
        self.assertEqual(run.files["parser"], "v1")
        run = make_run(
            plan(),
            call("inspect_fixture"),
            call("get_and_replace", text="bad"),
            "missing evidence",
            review_checkpoint_steps=1,
        )
        self.assertEqual(await send(run), "missing evidence")
        self.assertEqual(run.files["parser"], "v1")
        self.assertIn("No valid report", run.log[-1][2])

    async def test_no_implicit_privilege_switch_or_same_name_client_execution(self):
        run = make_run(plan(), call("get_and_replace", text="server"), "done")
        start = [{"role": "user", "content": "只给计划，等我确认"}]
        text = await send(run, start)
        self.assertIn("等待确认", text)
        self.assertEqual(run.files["parser"], "v1")
        approved = start + [{"role": "assistant", "content": text}, {"role": "user", "content": "批准"}]
        self.assertIn("环境", await send(run, approved, TOOLS))
        self.assertEqual(await send(run, approved), "done")
        self.assertEqual(run.files["parser"], "server")
        run = make_run(plan(), call("get_and_replace", text="client"))
        res = await run.engine.run_completion(
            "brain+worker", USER, [call("get_and_replace")], None, None, None, {}, run.backend
        )
        self.assertEqual(res["tool_calls"][0]["function"]["name"], "get_and_replace")
        self.assertFalse(run.trace)
        run = make_run(plan(), call("get_and_replace", text="not allowed"))
        self.assertIn("暂停", await send(run, tool_choice="none"))
        self.assertFalse(run.trace)

    async def test_timeout_unknown_state_and_call_budget(self):
        for scenario in ("timeout", "exception"):
            seen = []

            async def unavailable(ctx, args, mode=scenario, trace=seen):
                trace.append(ctx.call_id)
                if mode == "timeout":
                    await asyncio.sleep(2)
                raise RuntimeError("PRIVATE_ADAPTER_DETAILS")

            run = make_run(
                plan(), call("get_and_replace", text="v2"), callback=unavailable, gateway_timeout_sec=0.01
            )
            text = await send(run)
            self.assertIn("未自动重试", text)
            self.assertNotIn("PRIVATE", text)
            self.assertEqual(len(seen), 1)
        run = make_run(
            plan(),
            [call("inspect_fixture", "a"), call("get_and_replace", "b", text="v2")],
            max_gateway_calls=1,
        )
        self.assertIn("上限", await send(run))
        self.assertFalse(run.trace)

    async def test_unknown_state_interruption_stops_before_next_gateway_tool(self):
        ready, release = asyncio.Event(), asyncio.Event()

        async def late_call():
            ready.set()
            await release.wait()
            return call("get_and_replace", text="late")

        run = make_run(plan(), late_call, report(), "cancelled")
        pending = asyncio.create_task(send(run, sid="shared"))
        await asyncio.wait_for(ready.wait(), 2)
        try:
            answer = await send(run, [{"role": "user", "content": "取消"}], sid="shared")
            self.assertEqual(answer, "cancelled")
        finally:
            release.set()
        self.assertIn("取代", await pending)
        self.assertFalse(run.trace)

    def test_reserved_tool_registration_fails_on_startup(self):
        with self.assertRaises(ValueError):
            OrchestratorEngine(
                OrchestratorConfig(),
                gateway_tools=[
                    GatewayTool("enter_plan_mode", "invalid", {"type": "object"}, lambda *_: None)
                ],
            )

    async def test_parallel_reads_are_bounded_ordered_and_never_cross_a_write(self):
        await self._ordered_read_batch(True, expected_peak=2)
        await self._ordered_read_batch(False, expected_peak=1)

    async def _ordered_read_batch(self, parallel, expected_peak):
        active = peak = 0
        trace = []

        async def read(ctx, args):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            trace.append("begin%d" % args["n"])
            await asyncio.sleep(0.005 if args["n"] == 1 else 0)
            active -= 1
            trace.append("end%d" % args["n"])
            return ToolResult("observed-%d" % args["n"])

        async def edit(ctx, args):
            self.assertEqual(active, 0)
            trace.append("write")
            return ToolResult("done")

        ops = [call("inspect", str(i), n=i) for i in range(1, 5)]
        ops.insert(3, call("update", "barrier"))
        run = Replay(plan(), ops, "verified")
        run.engine = OrchestratorEngine(
            OrchestratorConfig(gateway_parallel_reads=2),
            gateway_tools=[
                GatewayTool("inspect", "read", {"type": "object"}, read, read_only=True, parallel_safe=True),
                GatewayTool("update", "write", {"type": "object"}, edit),
            ],
        )
        output = await send(run, parallel_tool_calls=parallel)
        self.assertEqual(output, "verified")
        self.assertEqual(peak, expected_peak)
        self.assertLess(trace.index("end3"), trace.index("write"))
        self.assertLess(trace.index("write"), trace.index("begin4"))
        result = run.log[-1][2]
        self.assertLess(result.index("observed-1"), result.index("observed-2"))

    async def test_gateway_verification_fails_twice_then_planner_repairs(self):
        attempts = []

        async def verify(ctx, args):
            attempts.append(ctx)
            return ToolResult("failure " + str(len(attempts)), is_error=True)

        run = Replay(plan(), call("check"), call("check"), report(), plan("repair"), "recovered")
        run.engine = OrchestratorEngine(
            OrchestratorConfig(),
            gateway_tools=[GatewayTool("check", "check fixture", {"type": "object"}, verify)],
        )
        self.assertEqual(await send(run), "recovered")
        self.assertEqual(len(attempts), 2)
        self.assertIn("same verification failed 2 times", run.log[3][2])
        self.assertEqual(run.log[3][1], ["enter_plan_mode"])
        self.assertIn("repair", run.log[-1][2])

    async def test_gateway_only_ignores_attached_client_tools_and_rejects_forced_calls(self):
        run = make_run(plan(), call("get_and_replace", text="v2"), "done", gateway_only=True)
        reply = await send(run, tools=TOOLS)
        self.assertEqual(reply, "done")
        self.assertEqual(run.files["parser"], "v2")
        self.assertNotIn("Edit", str([record[1] for record in run.log]))
        forced = await send(run, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "Edit"}})
        self.assertIn("客户端指定", forced)
        self.assertEqual(len(run.log), 3)
        run = make_run(plan(), "patch", gateway_only=True)
        self.assertEqual(await send(run, tools=TOOLS, tool_choice="none"), "patch")
        self.assertEqual(run.log[1][1], ["enter_plan_mode"])
        self.assertFalse(run.trace)
        run = Replay(plan(), "text patch", gateway_only=True)
        self.assertEqual(await send(run, tools=TOOLS), "text patch")
        self.assertIn("Text-only", run.log[1][2])
