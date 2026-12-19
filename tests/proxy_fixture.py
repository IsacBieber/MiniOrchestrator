"""Loopback-only HTTP fixtures for tests/proxy_roundtrip.py. No private model traffic."""

import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import contextmanager
import yaml

REPO = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
MODEL = "orchestrator"
AUTH = "sk-local-only-smoke-key"
CALLS = []
REPLIES = []


def call(name, **args):
    return {
        "type": "function",
        "id": "backend_id",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def handoff(task="TEST_PLAN"):
    return call("exit_plan_mode", plan=task, stop_conditions="if api missing")


def progress():
    return call(
        "enter_plan_mode",
        reason="scheduled review",
        summary="edited parser",
        verified="results ok",
        remaining="none",
    )


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": n,
            "description": "demo",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
    for n in ("Read", "Edit", "Bash")
]


class Service(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length"))))
        if AUTH in str(self.headers) or AUTH in str(data):
            self.send_error(403, "Outer credential leaked")
            return
        names = [t.get("function", t)["name"] for t in data.get("tools") or []]
        CALLS.append((data, names, self.headers.get("X-Litellm-Session-Id")))
        if not REPLIES:
            self.send_error(400, "Unexpected model call")
            return
        result = REPLIES.pop(0)
        end = "stop" if isinstance(result, str) else "tool_calls"
        message = (
            {"role": "assistant", "content": result}
            if end == "stop"
            else {"role": "assistant", "content": None, "tool_calls": [result]}
        )
        if "flash" in data["model"].lower():
            message["reasoning_content"] = "synthetic_provider_marker"
        base = dict(id="chatcmpl-test", model=data["model"], created=int(time.time()))
        usage = dict(prompt_tokens=3, completion_tokens=2, total_tokens=5)
        if self.path.rstrip("/").endswith("/responses"):
            # Ordinary OpenAI model groups can use the native Responses endpoint,
            # whereas this plugin calls the internal Chat Completions route.
            item = dict(
                type="message",
                id="msg_test",
                role="assistant",
                status="completed",
                content=[dict(type="output_text", text=result, annotations=[])],
            )
            res = dict(
                id="resp_test",
                object="response",
                created_at=int(time.time()),
                status="completed",
                model=data["model"],
                output=[item],
                parallel_tool_calls=False,
                instructions=None,
                tools=[],
                tool_choice="auto",
                metadata={},
                usage=dict(input_tokens=3, output_tokens=2, total_tokens=5),
            )
            if data.get("stream"):
                index = dict(item_id=item["id"], output_index=0, content_index=0)
                events = [
                    dict(type="response.created", response=dict(res, status="in_progress", output=[])),
                    dict(
                        type="response.output_item.added",
                        output_index=0,
                        item=dict(item, status="in_progress", content=[]),
                    ),
                    dict(type="response.content_part.added", **index, part=dict(item["content"][0], text="")),
                    dict(type="response.output_text.delta", **index, delta=result, logprobs=[]),
                    dict(type="response.output_text.done", **index, text=result, logprobs=[]),
                    dict(type="response.content_part.done", **index, part=item["content"][0]),
                    dict(type="response.output_item.done", output_index=0, item=item),
                    dict(type="response.completed", response=res),
                ]
                body = "".join(
                    "event: "
                    + event["type"]
                    + "\ndata: "
                    + json.dumps(dict(event, sequence_number=i))
                    + "\n\n"
                    for i, event in enumerate(events)
                ).encode()
                mt = "text/event-stream"
            else:
                body, mt = json.dumps(res).encode(), "application/json"
        elif data.get("stream"):
            if end == "tool_calls":
                result["index"] = 0
            sse = []
            # Send role, optional thinking and visible content as separate deltas.
            parts = [({"role": message.pop("role")}, None)]
            if "reasoning_content" in message:
                parts.append(({"reasoning_content": message.pop("reasoning_content")}, None))
            parts.extend([(message, None), ({}, end)])
            for delta, finish in parts:
                out = dict(
                    **base,
                    object="chat.completion.chunk",
                    choices=[dict(index=0, delta=delta, finish_reason=finish)],
                )
                if finish:
                    out["usage"] = usage
                sse.append("data: " + json.dumps(out) + "\n\n")
            body = ("".join(sse) + "data: [DONE]\n\n").encode()
            mt = "text/event-stream"
        else:
            body = json.dumps(
                dict(
                    **base,
                    object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=end)],
                    usage=usage,
                )
            ).encode()
            mt = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", mt)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def request(port, path, body=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=18)
    try:
        headers = {"Content-Type": "application/json"}
        if path == "/v1/messages":
            headers.update({"x-api-key": AUTH, "anthropic-version": "2023-06-01"})
        else:
            headers["Authorization"] = "Bearer " + AUTH
        conn.request(
            "GET" if body is None else "POST",
            path,
            body=json.dumps(body).encode() if body is not None else None,
            headers=headers,
        )
        r = conn.getresponse()
        content = r.read().decode()
        if r.status != 200:
            raise RuntimeError((r.status, path, content[:1000]))
        if body and body.get("stream"):
            return [
                json.loads(line[5:].strip())
                for line in content.splitlines()
                if line.startswith("data:") and "[DONE]" not in line
            ]
        return json.loads(content)
    finally:
        conn.close()


@contextmanager
def proxy(managed=False):
    server = ThreadingHTTPServer((HOST, 0), Service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as td:
        cache = (
            os.environ.get("CUSTOM_TIKTOKEN_CACHE_DIR")
            or os.environ.get("TIKTOKEN_CACHE_DIR")
            or str(Path(tempfile.gettempdir()) / "data-gym-cache")
        )
        cfg = yaml.safe_load((REPO / "examples/litellm_config.yaml").read_text(encoding="utf8"))
        if managed:
            cfg["litellm_settings"]["custom_provider_map"][0]["custom_handler"] = "gateway_handler.handler"
        for item in cfg["model_list"]:
            p = item["litellm_params"]
            if p.get("api_base"):
                p["api_base"] = f"http://{HOST}:{server.server_port}/v1"
                p["api_key"] = "fake-backend"
        cfg.setdefault("general_settings", {})["master_key"] = AUTH
        cfg["litellm_settings"]["telemetry"] = False
        cfg["router_settings"]["num_retries"] = 0
        path = Path(td) / "config.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf8")
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in (
                "SYSTEMROOT",
                "WINDIR",
                "COMSPEC",
                "TEMP",
                "TMP",
                "PATH",
                "PATHEXT",
                "USERPROFILE",
                "LOCALAPPDATA",
                "APPDATA",
                "PROGRAMDATA",
                "SYSTEMDRIVE",
                "PROCESSOR_ARCHITECTURE",
                "PROGRAMFILES",
            )
        }
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            TIKTOKEN_CACHE_DIR=cache,
            CUSTOM_TIKTOKEN_CACHE_DIR=cache,
            PYTHONIOENCODING="utf-8",
            PYTHONPATH=os.pathsep.join((str(REPO), str(REPO / "examples"))),
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            LITELLM_TELEMETRY="False",
            DO_NOT_TRACK="1",
            NO_PROXY="127.0.0.1,localhost",
            MINI_ORCH_REVIEW_STEPS="1",
        )
        with (Path(td) / "proxy.log").open("w+", encoding="utf8") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--host",
                    HOST,
                    "--port",
                    str(port),
                    "--config",
                    str(path),
                ],
                env=env,
                cwd=td,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                start = time.monotonic()
                while proc.poll() is None:
                    try:
                        inventory = request(port, "/v1/models")
                    except (OSError, http.client.HTTPException):
                        if time.monotonic() - start > 80:
                            raise TimeoutError("proxy startup timeout") from None
                        time.sleep(0.2)
                        continue
                    names = [r["id"] for r in inventory["data"]]
                    print("MODELS", names, flush=True)
                    assert MODEL in names
                    inventory = request(port, "/model/info")
                    (info,) = [
                        entry["model_info"] for entry in inventory["data"] if entry["model_name"] == MODEL
                    ]
                    assert info["mode"] == "chat" and info["supports_function_calling"] is True
                    break
                else:
                    raise RuntimeError("proxy stopped during startup")
                yield port
            except Exception:
                log.seek(0)
                print(log.read()[-2400:], file=sys.stderr)
                raise
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(15)
                server.shutdown()
                server.server_close()
                thread.join(5)


if __name__ == "__main__":
    # The proxy subprocess can only open loopback connections. Unavailable model
    # metadata or token vocabularies must not trigger external test traffic.
    def local_only(event, args):
        if event == "socket.connect" and isinstance(args[1], tuple):
            if str(args[1][0]) not in ("localhost", "::1", HOST):
                raise OSError("External connections disabled for the integration test")

    sys.addaudithook(local_only)
    from litellm.proxy.proxy_cli import run_server

    run_server()
