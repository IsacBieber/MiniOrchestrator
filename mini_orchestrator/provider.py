"""LiteLLM CustomLLM provider adapter for MiniOrchestrator."""

from __future__ import annotations

import asyncio
import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, Iterable, Iterator, List, Optional, Tuple

from mini_orchestrator.config import OrchestratorConfig
from mini_orchestrator.engine import BackendCaller, OrchestratorEngine
from mini_orchestrator.gateway_tools import GatewayTool

try:
    import litellm  # type: ignore
    from litellm import CustomLLM  # type: ignore
    from litellm.types.utils import (  # type: ignore
        ChatCompletionMessageToolCall,
        Choices,
        Function,
        Message,
        ModelResponse,
        Usage,
    )

    _HAS_LITELLM = True
except ImportError:
    litellm = None  # type: ignore
    _HAS_LITELLM = False

    class CustomLLM:  # type: ignore[no-redef]
        """Fallback base class when running unit tests without litellm installed."""

        def __init__(self) -> None:
            pass


_PASSTHROUGH_KEYS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "stream_options",
    "presence_penalty",
    "frequency_penalty",
    "timeout",
)


def _extract_call_context(
    kwargs: Dict[str, Any],
) -> Tuple[
    List[Dict[str, Any]],
    Dict[str, Any],
    Dict[str, Any],
    Optional[str],
    Dict[str, Any],
]:
    optional_params = kwargs.get("optional_params")
    opt = dict(optional_params) if isinstance(optional_params, dict) else {}

    tools = opt.get("tools")
    if tools is None:
        tools = kwargs.get("tools")
    eff_tools: List[Dict[str, Any]] = list(tools) if isinstance(tools, list) else []

    metadata = opt.get("metadata")
    if metadata is None:
        metadata = kwargs.get("metadata")
    eff_metadata: Dict[str, Any] = dict(metadata) if isinstance(metadata, dict) else {}

    headers: Dict[str, Any] = {}
    for src in (
        kwargs.get("headers"),
        opt.get("headers"),
        kwargs.get("extra_headers"),
        opt.get("extra_headers"),
    ):
        if isinstance(src, dict):
            headers.update(src)

    # LiteLLM Proxy places request headers in metadata/litellm_params in some versions
    lp = kwargs.get("litellm_params")
    if isinstance(lp, dict):
        for key in ("metadata", "litellm_metadata"):
            if isinstance(lp.get(key), dict):
                eff_metadata.update(lp[key])
        if lp.get("litellm_session_id"):
            eff_metadata["session_id"] = lp["litellm_session_id"]
        for hsrc in (lp.get("headers"), lp.get("extra_headers")):
            if isinstance(hsrc, dict):
                headers.update(hsrc)

    # Proxy v1.114 carries the end user in auth metadata, and may nest
    # conversation identifiers under requester_metadata (notably Responses).
    proxy = lp.get("proxy_server_request") if isinstance(lp, dict) else None
    proxy = proxy if isinstance(proxy, dict) else {}
    body = proxy.get("body") if isinstance(proxy.get("body"), dict) else {}
    request_meta = eff_metadata.get("requester_metadata")
    request_meta = request_meta if isinstance(request_meta, dict) else {}
    body_meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
    for key in ("session_id", "conversation_id"):
        value = request_meta.get(key) or body_meta.get(key)
        if value and not eff_metadata.get(key):
            eff_metadata[key] = value
    for source in (eff_metadata.get("headers"), proxy.get("headers")):
        if isinstance(source, dict):
            for key, value in source.items():
                lower = str(key).lower()
                if lower in ("x-litellm-session-id", "x-session-id", "x-claude-code-session-id"):
                    headers[lower] = value
    user = (
        eff_metadata.get("user_api_key_end_user_id")
        or opt.get("user")
        or kwargs.get("user")
        or body.get("user")
        or request_meta.get("user_id")
        or body_meta.get("user_id")
    )
    eff_user = str(user) if user else None

    passthrough: Dict[str, Any] = {}
    for key in _PASSTHROUGH_KEYS:
        val = opt.get(key)
        if val is None:
            val = kwargs.get(key)
        if val is not None:
            passthrough[key] = val

    extra_body: Dict[str, Any] = {}
    for eb in (opt.get("extra_body"), kwargs.get("extra_body")):
        if isinstance(eb, dict):
            extra_body.update(eb)
    if extra_body:
        passthrough["extra_body"] = extra_body

    return eff_tools, eff_metadata, headers, eff_user, passthrough


def _to_model_response(result: Dict[str, Any]) -> Any:
    if not _HAS_LITELLM:
        return {
            "id": "chatcmpl-mini-orch",
            "object": "chat.completion",
            "model": result.get("model", "orchestrator"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": result.get("finish_reason", "stop"),
                    "message": {
                        "role": "assistant",
                        "content": result.get("content") or "",
                        "tool_calls": result.get("tool_calls") or None,
                    },
                }
            ],
            "usage": result.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    raw_tcs = result.get("tool_calls") or []
    tc_objs: Optional[List[Any]] = None
    if raw_tcs:
        tc_objs = []
        for idx, tc in enumerate(raw_tcs):
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            tc_objs.append(
                ChatCompletionMessageToolCall(
                    id=str(tc.get("id") or ("call_%d" % idx)),
                    type="function",
                    function=Function(
                        name=str(fn.get("name") or ""),
                        arguments=str(fn.get("arguments") or "{}"),
                    ),
                )
            )

    usage_dict = result.get("usage") or {}
    return ModelResponse(
        choices=[
            Choices(
                finish_reason=result.get("finish_reason") or "stop",
                index=0,
                message=Message(
                    content=result.get("content") or ("" if not tc_objs else None),
                    role="assistant",
                    tool_calls=tc_objs,
                ),
            )
        ],
        model=result.get("model") or "orchestrator",
        usage=Usage(
            prompt_tokens=int(usage_dict.get("prompt_tokens") or 0),
            completion_tokens=int(usage_dict.get("completion_tokens") or 0),
            total_tokens=int(usage_dict.get("total_tokens") or 0),
        ),
    )


async def _default_litellm_backend(
    target_model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    stream: bool,
    extra_headers: Dict[str, str],
    extra_body: Dict[str, Any],
    passthrough_params: Dict[str, Any],
) -> Any:
    if not _HAS_LITELLM:
        raise RuntimeError("litellm is not installed in this Python environment.")

    call_kwargs: Dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "stream": stream,
    }
    if tools:
        call_kwargs["tools"] = tools

    for k, v in passthrough_params.items():
        if k == "extra_body":
            continue
        # Only forward tool_choice when tools are present
        if k == "tool_choice" and not tools:
            continue
        call_kwargs[k] = copy.deepcopy(v)

    if extra_headers:
        call_kwargs["extra_headers"] = extra_headers
        sticky_id = extra_headers.get("X-Litellm-Session-Id")
        if sticky_id:
            call_kwargs["metadata"] = {"session_id": sticky_id}
    if extra_body:
        call_kwargs["extra_body"] = extra_body

    # Prefer the live LiteLLM Proxy llm_router when running inside `litellm --config ...`
    router = None
    try:
        from litellm.proxy import proxy_server  # type: ignore

        router = getattr(proxy_server, "llm_router", None)
    except Exception:
        router = None

    if router is not None:
        return await router.acompletion(**call_kwargs)
    return await litellm.acompletion(**call_kwargs)


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Inside an active event loop: run in a dedicated worker thread
    box: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["result"] = asyncio.run(coro)
        except BaseException as exc:
            box["error"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box.get("result")


class MiniOrchestratorHandler(CustomLLM):
    """LiteLLM CustomLLM handler registered via custom_provider_map."""

    def __init__(
        self,
        config: Optional[OrchestratorConfig] = None,
        backend_call: Optional[BackendCaller] = None,
        gateway_tools: Iterable[GatewayTool] = (),
    ) -> None:
        super().__init__()
        self.config = config if config is not None else OrchestratorConfig.from_env()
        self.engine = OrchestratorEngine(self.config, gateway_tools=gateway_tools)
        self._backend_call: BackendCaller = (
            backend_call if backend_call is not None else _default_litellm_backend
        )

    async def acompletion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Any:
        tools, metadata, headers, user, passthrough = _extract_call_context(kwargs)
        result = await self.engine.run_completion(
            model=model,
            messages=messages,
            tools=tools,
            metadata=metadata,
            headers=headers,
            user=user,
            passthrough_params=passthrough,
            backend_call=self._backend_call,
        )
        return _to_model_response(result)

    async def astreaming(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> AsyncIterator[Dict[str, Any]]:
        tools, metadata, headers, user, passthrough = _extract_call_context(kwargs)
        async for chunk in self.engine.run_streaming(
            model=model,
            messages=messages,
            tools=tools,
            metadata=metadata,
            headers=headers,
            user=user,
            passthrough_params=passthrough,
            backend_call=self._backend_call,
        ):
            yield chunk

    def completion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Any:
        return _run_coro_sync(self.acompletion(model=model, messages=messages, **kwargs))

    def streaming(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Iterator[Dict[str, Any]]:
        # Pull one chunk at a time, even from a caller with an already running loop.
        stream = self.astreaming(model=model, messages=messages, **kwargs)
        with ThreadPoolExecutor(max_workers=1) as worker:
            loop = asyncio.new_event_loop()
            try:
                while True:
                    try:
                        item = worker.submit(loop.run_until_complete, stream.__anext__()).result()
                    except StopAsyncIteration:
                        break
                    yield item
            finally:
                try:
                    worker.submit(loop.run_until_complete, stream.aclose()).result()
                    worker.submit(loop.run_until_complete, loop.shutdown_asyncgens()).result()
                finally:
                    loop.close()


handler = MiniOrchestratorHandler()
