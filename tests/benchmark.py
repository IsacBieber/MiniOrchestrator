"""Reproducible scheduler benchmark. No real inference, network, credentials or workspace tools."""

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import sys

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": "Local test fixture",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
    for name in ("Read", "Edit", "Test")
]


def answer(tool=None, **args):
    message = {"role": "assistant", "content": "" if tool else "done"}
    if tool:
        message["tool_calls"] = [
            {
                "type": "function",
                "id": "same_backend_id",
                "function": {"name": tool, "arguments": json.dumps(args)},
            }
        ]
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if tool else "stop"}]}


async def measure(config, engine, steps, size, confirm):
    count = Counter()
    payload = 0
    sent = 0
    e = engine(config())

    async def scripted(model, history, tools, *_):
        nonlocal payload, sent
        payload += len(json.dumps([history, tools], ensure_ascii=False, separators=(",", ":")).encode())
        if model == "deepseek-brain":
            count["planner"] += 1
            if sent == steps:
                return answer()
            plan = {"plan": "Check all parser fixtures. Run the remaining tests and report."}
            if confirm and count["planner"] > 1:
                plan["continue_plan"] = True
            return answer("exit_plan_mode", **plan)
        if [t["function"]["name"] for t in tools] == ["enter_plan_mode"]:
            count["report"] += 1
            return answer(
                "enter_plan_mode",
                reason="scheduled",
                summary=f"{sent} checks",
                verified="tests passed",
                remaining=str(steps - sent),
            )
        count["worker"] += 1
        if sent >= steps:
            return answer()
        sent += 1
        return answer("Test", path="fixtures/%d" % sent)

    messages = [{"role": "user", "content": "Check all parser fixtures."}]
    try:
        for i in range(steps + 1):
            result = await e.run_completion(
                "deepseek-brain+qwen-worker", messages, TOOLS, None, None, None, {}, scripted
            )
            if not result["tool_calls"]:
                if result["state"] != "PAUSED":
                    assert i == steps and result["content"] == "done", result
                return {
                    "steps": steps,
                    "completed": i,
                    "paused": result["state"] == "PAUSED",
                    "planner": count["planner"],
                    "worker": count["worker"],
                    "reports": count["report"],
                    "calls": sum(count.values()),
                    "bytes": payload,
                }
            (tool,) = result["tool_calls"]
            assert tool["function"]["name"] == "Test"
            line = "fixture=%05d expected=00001234 actual=00001234 status=OK\n" % i
            content = (line * (1 + size // len(line)))[:size]
            messages += [
                {"role": "assistant", "content": "", "tool_calls": [tool]},
                {"role": "tool", "tool_call_id": tool["id"], "content": content},
            ]
        raise AssertionError("The fixture did not terminate")
    finally:
        e.store.close()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 1, 12, 24, 48, 100])
    parser.add_argument("--bytes", type=int, default=4096)
    parser.add_argument("--no-confirm", action="store_true", help="Omit the explicit continue_plan signal.")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from mini_orchestrator.config import OrchestratorConfig
    from mini_orchestrator.engine import OrchestratorEngine

    for n in args.steps:
        print(
            json.dumps(
                await measure(OrchestratorConfig, OrchestratorEngine, n, args.bytes, not args.no_confirm)
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
