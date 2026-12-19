"""Optional local SDK contract check. Requires LiteLLM; no proxy, API key or model server."""

import asyncio
import json
import os
from pathlib import Path
import sys

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["LITELLM_TELEMETRY"] = "False"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import litellm  # noqa: E402

from mini_orchestrator.config import OrchestratorConfig  # noqa: E402
from mini_orchestrator.provider import MiniOrchestratorHandler  # noqa: E402
from test_alignment import USER, TOOLS, call, plan, report  # noqa: E402


async def roundtrip(api, stream, cid=None):
    kwargs = dict(
        model="mini_orchestrator/brain+worker",
        stream=stream,
        metadata={"session_id": "%s-%s" % (api, stream)},
    )
    if api == "chat":
        history = USER + (
            [
                {"role": "assistant", "content": "", "tool_calls": [call("Edit", cid)]},
                {"role": "tool", "tool_call_id": cid, "content": "ok"},
            ]
            if cid
            else []
        )
        res = await litellm.acompletion(messages=history, tools=TOOLS, **kwargs)
        if stream:
            parts = [c.choices[0].delta async for c in res if c.choices]
        else:
            parts = [res.choices[0].message]
        tools = [(t.id, t.function.name) for o in parts for t in (o.tool_calls or []) if t.id]
        return tools, "".join(o.content or "" for o in parts)
    if api == "responses":
        history = USER + (
            [
                {
                    "type": "function_call",
                    "name": "Edit",
                    "arguments": "{}",
                    "call_id": cid,
                    "id": "fc_" + cid,
                },
                {"type": "function_call_output", "call_id": cid, "output": "ok"},
            ]
            if cid
            else []
        )
        res = await litellm.aresponses(
            input=history, tools=[{"type": "function", **t["function"]} for t in TOOLS], **kwargs
        )
        if stream:
            completed = [event.response async for event in res if event.type == "response.completed"]
            (res,) = completed
        tools = [(t.call_id, t.name) for t in res.output if t.type == "function_call"]
        return tools, "".join(
            c.text for t in res.output if t.type == "message" for c in t.content if c.type == "output_text"
        )
    history = USER + (
        [
            {"role": "assistant", "content": [{"type": "tool_use", "name": "Edit", "input": {}, "id": cid}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid, "content": "ok"}]},
        ]
        if cid
        else []
    )
    schemas = [
        {"name": t["function"]["name"], "input_schema": t["function"]["parameters"], "description": "stub"}
        for t in TOOLS
    ]
    res = await litellm.anthropic.messages.acreate(messages=history, max_tokens=100, tools=schemas, **kwargs)
    if stream:
        events = [
            json.loads(line[6:])
            async for x in res
            for line in x.decode().splitlines()
            if line.startswith("data: ")
        ]
        blocks = [e["content_block"] for e in events if e["type"] == "content_block_start"]
        msg = "".join(
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta"
        )
    else:
        blocks = res["content"]
        msg = "".join(c["text"] for c in blocks if c["type"] == "text")
    return [(t["id"], t["name"]) for t in blocks if t["type"] == "tool_use"], msg


async def main():
    calls = []
    replies = []

    async def backend(model, messages, tools, stream, headers, extra_body, params):
        calls.append(model)
        if checkpoint and len(calls) == 3:
            assert [t["function"]["name"] for t in tools] == ["enter_plan_mode"]
            assert params["tool_choice"] == "required"
        if len(calls) == 4:
            assert "edited parser" in str(messages)
            assert "PLAN-A" in str(messages)
        value = replies.pop(0)
        msg = {"role": "assistant", "content": value if isinstance(value, str) else ""}
        end = "stop"
        if isinstance(value, dict):
            msg["tool_calls"] = [value]
            end = "tool_calls"
        if not stream:
            return litellm.ModelResponse(model=model, choices=[{"message": msg, "finish_reason": end}])

        async def chunks():
            for tc in msg.get("tool_calls", []):
                tc["index"] = 0
            yield {"choices": [{"delta": msg}]}
            yield {"choices": [{"delta": {}, "finish_reason": end}]}

        return chunks()

    handler = MiniOrchestratorHandler(OrchestratorConfig(review_checkpoint_steps=1), backend)
    litellm.custom_provider_map = [{"provider": "mini_orchestrator", "custom_handler": handler}]
    litellm.utils.custom_llm_setup()
    for api in ("chat", "responses", "messages"):
        for stream in (False, True):
            for checkpoint in (False, True):
                handler.config.review_checkpoint_steps = 1 if checkpoint else 12
                calls.clear()
                replies[:] = (
                    [plan(), call("Edit", "repeated_id")] + ([report()] if checkpoint else []) + ["OK"]
                )
                tools, text = await roundtrip(api, stream)
                assert len(tools) == 1 and tools[0][1] == "Edit" and not text, (tools, text)
                cid = tools[0][0]
                assert cid
                tools, text = await roundtrip(api, stream, cid)
                assert not tools and text == "OK", (tools, text)
                assert calls == ["brain", "worker", "worker"] + (["brain"] if checkpoint else []), calls
                print("OK", api, "stream" if stream else "nonstream", "review" if checkpoint else "direct")


if __name__ == "__main__":
    asyncio.run(main())
