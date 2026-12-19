"""Run the real LiteLLM proxy and router with scripted OpenAI-compatible HTTP models."""

from proxy_fixture import proxy, request, CALLS, REPLIES, MODEL, TOOLS, handoff, progress, call
import json

APIS = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "messages": "/v1/messages"}


def text(s):
    return [{"role": "user", "content": s}]


def send(port, api, stream, history, tools=True, model=MODEL, user=None):
    payload = {"model": model, "stream": stream}
    if api == "chat":
        payload["messages"] = history
        if tools:
            payload["tools"] = TOOLS
    if api == "responses":
        payload["input"] = history
        if tools:
            payload["tools"] = [{"type": "function", **t["function"]} for t in TOOLS]
    if api == "messages":
        payload["max_tokens"] = 800
        payload["messages"] = history
        if tools:
            payload["tools"] = [
                {
                    "name": t["function"]["name"],
                    "input_schema": t["function"]["parameters"],
                    "description": "demo",
                }
                for t in TOOLS
            ]
    if user:
        if api == "messages":
            payload["metadata"] = {"user_id": user}
        else:
            payload["user"] = user
    r = request(port, APIS[api], payload)
    if model == MODEL:
        for token in (
            "exit_plan_mode",
            "enter_plan_mode",
            "mini_orch_read_result",
            "synthetic_provider_marker",
            "TEST_PLAN",
        ):
            assert token not in json.dumps(r), ("leak", token)
    if api == "chat":
        parts = (
            [c["choices"][0]["delta"] for c in r if c.get("choices")]
            if stream
            else [r["choices"][0]["message"]]
        )
        reply = "".join(x.get("content") or "" for x in parts)
        blocks = [t for x in parts for t in x.get("tool_calls") or [] if t.get("id")]
        names = [(t["id"], t["function"]["name"]) for t in blocks]
        ms = {c.get("model") for c in r} if stream else {r["model"]}
    if api == "responses":
        if stream:
            full = [e["response"] for e in r if e.get("type") == "response.completed"]
            assert len(full) == 1, str(r)[:450]
            r = full[0]
        ms = {r.get("model")}
        names = [(t["call_id"], t["name"]) for t in r["output"] if t["type"] == "function_call"]
        reply = "".join(
            c["text"]
            for t in r["output"]
            if t["type"] == "message"
            for c in t["content"]
            if c["type"] == "output_text"
        )
    if api == "messages":
        if stream:
            blocks = [e["content_block"] for e in r if e.get("type") == "content_block_start"]
            reply = "".join(
                e["delta"]["text"]
                for e in r
                if e.get("type") == "content_block_delta" and e["delta"]["type"] == "text_delta"
            )
            ms = {e["message"]["model"] for e in r if e.get("type") == "message_start"}
        else:
            blocks = r["content"]
            reply = "".join(t["text"] for t in blocks if t["type"] == "text")
            ms = {r.get("model")}
        names = [(t["id"], t["name"]) for t in blocks if t["type"] == "tool_use"]
    assert ms == {model}, ms
    return names, reply


def back(api, cid, name, output="OK"):
    if api == "chat":
        return [
            {"role": "assistant", "content": None, "tool_calls": [dict(call(name, path="a"), id=cid)]},
            {"role": "tool", "tool_call_id": cid, "content": output},
        ]
    if api == "responses":
        return [
            {
                "type": "function_call",
                "name": name,
                "call_id": cid,
                "arguments": '{"path":"a"}',
                "id": "fc_" + cid,
            },
            {"type": "function_call_output", "call_id": cid, "output": output},
        ]
    return [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "name": name, "id": cid, "input": {"path": "a"}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid, "content": output}]},
    ]


def seq():
    return "".join("P" if "flash" in d["model"].lower() else "W" for d, _, _ in CALLS)


def run(port, api, stream, scenario):
    CALLS.clear()
    m = text("Fix parser")
    if scenario == "ordinary":
        REPLIES[:] = ["ordinary reply"]
        assert send(port, api, stream, m, False, "deepseek-brain") == ([], "ordinary reply")
        assert seq() == "P" and not CALLS[0][1]
    if scenario == "direct":
        REPLIES[:] = ["answer"]
        assert send(port, api, stream, text("Explain this function"), False) == ([], "answer")
        assert seq() == "P"
    if scenario == "replan":
        REPLIES[:] = [
            handoff(),
            call("enter_plan_mode", reason="missing interface"),
            handoff("Revised plan"),
            "done",
        ]
        assert send(port, api, stream, m, False) == ([], "done")
        assert seq() == "PWPW"
        assert "missing interface" in str(CALLS[2][0])
        assert "Revised plan" in str(CALLS[3][0])
    if scenario == "identity":
        REPLIES[:] = [handoff(), call("Edit", path="a"), progress(), "finished"]
        (tool,), _ = send(port, api, stream, m, user="alice")
        follow = m + back(api, *tool)
        denied, notice = send(port, api, stream, follow, user="bob")
        assert not denied and "暂停" in notice and len(CALLS) == 2, (api, stream, notice)
        assert send(port, api, stream, follow, user="alice") == ([], "finished")
        assert seq() == "PWWP"
    if scenario == "isolation":
        REPLIES[:] = [
            handoff("PLAN-A"),
            call("Edit", path="a"),
            handoff("PLAN-B"),
            call("Edit", path="a"),
            progress(),
            "finish B",
            progress(),
            "finish A",
        ]
        (a,), _ = send(port, api, stream, m)
        (b,), _ = send(port, api, stream, m)
        assert a[0] != b[0]
        for tool, expected in [(b, "B"), (a, "A")]:
            history = m + back(api, *tool)
            assert send(port, api, stream, history) == ([], "finish " + expected)
            assert "PLAN-" + expected in str(CALLS[-1][0]["messages"])
            count = len(CALLS)
            duplicate, notice = send(port, api, stream, history)
            assert not duplicate and "暂停" in notice and len(CALLS) == count
    if scenario == "no-tools":
        REPLIES[:] = [handoff(), "hello"]
        assert send(port, api, stream, m, False) == ([], "hello")
        assert seq() == "PW"
    if scenario == "edit":
        REPLIES[:] = [handoff(), call("Edit", path="a"), progress(), "OK"]
        tools, msg = send(port, api, stream, m)
        assert len(tools) == 1 and tools[0][1] == "Edit" and not msg
        assert send(port, api, stream, m + back(api, *tools[0])) == ([], "OK")
        assert seq() == "PWWP"
        assert CALLS[2][1] == ["enter_plan_mode"] and CALLS[2][0].get("tool_choice") == "required"
        assert "TEST_PLAN" in str(CALLS[-1][0]) and "edited parser" in str(CALLS[-1][0])
        assert all("synthetic_provider_marker" not in str(d) for d, _, _ in CALLS)
    if scenario == "replay":
        REPLIES[:] = [call("Read", path="a"), handoff(), "job done"]
        tools, msg = send(port, api, stream, m)
        assert len(tools) == 1 and tools[0][1] == "Read" and not msg
        assert send(port, api, stream, m + back(api, *tools[0])) == ([], "job done")
        assert seq() == "PPW"
        assert "synthetic_provider_marker" in str(CALLS[1][0]), "replay missing"
        assert "synthetic_provider_marker" not in str(CALLS[2][0]), "replay leaked"
    if scenario == "approval":
        REPLIES[:] = [handoff("Plan ABC"), call("Edit", path="a")]
        m = text("先给我计划，等我确认后再改文件")
        t, p = send(port, api, stream, m)
        assert "MO-" in p and "Plan ABC" in p and not t
        t, _ = send(port, api, stream, m + [{"role": "assistant", "content": p}] + text("批准"))
        assert t and t[0][1] == "Edit"
        assert seq() == "PW"
    assert not REPLIES


def check_server_tools(port, api, stream, attach_tools):
    CALLS.clear()
    REPLIES[:] = [handoff(), call("normalize_json", document='{"b": 2, "a":1}'), progress(), "done"]
    assert send(port, api, stream, text("Normalize a JSON document and verify"), attach_tools) == ([], "done")
    assert seq() == "PWWP"
    assert CALLS[0][1] == ["exit_plan_mode"]
    assert CALLS[1][1] == ["normalize_json", "enter_plan_mode"]
    assert CALLS[2][1] == ["enter_plan_mode"]
    assert any(m.get("role") == "tool" and m["content"] == '{"a":1,"b":2}' for m in CALLS[2][0]["messages"])
    assert not REPLIES
    assert "TEST_PLAN" in str(CALLS[-1][0]["messages"])


def main():
    total = 0
    for managed in (False, True):
        with proxy(managed) as port:
            scenarios = (
                ("gateway-tools", "gateway-with-client-tools")
                if managed
                else (
                    "ordinary",
                    "direct",
                    "no-tools",
                    "edit",
                    "replay",
                    "approval",
                    "replan",
                    "isolation",
                    "identity",
                )
            )
            for api in APIS:
                for stream in (False, True):
                    for scenario in scenarios:
                        print("Checking", api, "stream" if stream else "nonstream", scenario, flush=True)
                        if managed:
                            check_server_tools(port, api, stream, scenario == "gateway-with-client-tools")
                        else:
                            run(port, api, stream, scenario)
                        total += 1
            if not managed:
                for first in APIS:
                    for second in APIS:
                        if first == second:
                            continue
                        CALLS.clear()
                        print("Checking cross-protocol", first, second, flush=True)
                        REPLIES[:] = [handoff("Cross-" + first), call("Edit", path="a"), progress(), "done"]
                        initial = text("Update the parser")
                        (tool,), _ = send(port, first, False, initial)
                        assert send(port, second, True, initial + back(second, *tool)) == ([], "done")
                        assert seq() == "PWWP" and "Cross-" + first in str(CALLS[-1][0])
                        total += 1
    print("OK", total, "proxy scenarios")


if __name__ == "__main__":
    main()
