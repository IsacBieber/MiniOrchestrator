"""Zero-dependency OpenAI-compatible HTTP client for LiteLLM / vLLM / SGLang."""

from __future__ import annotations

import copy
import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Union

from mini_orchestrator.config import Config

_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


class LLMError(Exception):
    """Raised when the upstream LLM/LiteLLM endpoint fails permanently."""


def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


class LLMClient:
    """Thin urllib client carrying LiteLLM sticky session headers."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def _build_headers(self, worker_id: str) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Litellm-Session-Id": worker_id,
            "X-Litellm-Trace-Id": worker_id,
        }
        if self.config.api_key:
            headers["Authorization"] = "Bearer %s" % self.config.api_key
        if self.config.user_id:
            headers["X-Litellm-User"] = self.config.user_id
        for k, v in self.config.extra_headers.items():
            headers[str(k)] = str(v)
        return headers

    def _request_json(
        self,
        url: str,
        method: str,
        headers: Dict[str, str],
        payload: Optional[Dict[str, Any]],
        timeout_sec: float,
    ) -> Dict[str, Any]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        max_attempts = 3
        backoff = 1.0
        last_exc: Optional[Exception] = None

        for attempt in range(max_attempts):
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise LLMError("Invalid JSON response from %s: %s" % (url, raw[:400])) from exc
                if not isinstance(data, dict):
                    raise LLMError("Unexpected non-object JSON response from %s" % url)
                return data
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                last_exc = LLMError("HTTP %d from %s: %s" % (exc.code, url, err_body))
                if exc.code in _RETRYABLE_HTTP_CODES and attempt + 1 < max_attempts:
                    self.config.log_debug("Retryable HTTP %d on attempt %d; sleeping %.1fs" % (exc.code, attempt + 1, backoff))
                    time.sleep(backoff)
                    backoff *= 2.0
                    continue
                raise last_exc from exc
            except urllib.error.URLError as exc:
                last_exc = LLMError("Network error calling %s: %s" % (url, exc.reason))
                if attempt + 1 < max_attempts:
                    self.config.log_debug("Network error on attempt %d (%s); sleeping %.1fs" % (attempt + 1, exc.reason, backoff))
                    time.sleep(backoff)
                    backoff *= 2.0
                    continue
                raise last_exc from exc
            except TimeoutError as exc:
                last_exc = LLMError("HTTP timeout after %.1fs calling %s" % (timeout_sec, url))
                if attempt + 1 < max_attempts:
                    time.sleep(backoff)
                    backoff *= 2.0
                    continue
                raise last_exc from exc

        raise last_exc or LLMError("Unknown error calling %s" % url)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        worker_id: str,
        thinking_override: Union[str, bool] = "auto",
        timeout_sec: Optional[float] = None,
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.config.validate_for_call()
        eff_model = model_override.strip() if isinstance(model_override, str) and model_override.strip() else self.config.model
        payload: Dict[str, Any] = {
            "model": eff_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.user_id:
            payload["user"] = self.config.user_id
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        if self.config.extra_body:
            payload = _deep_merge(payload, self.config.extra_body)

        if isinstance(thinking_override, bool):
            ctk = payload.get("chat_template_kwargs")
            if not isinstance(ctk, dict):
                ctk = {}
            ctk["enable_thinking"] = thinking_override
            payload["chat_template_kwargs"] = ctk

        eff_timeout = timeout_sec if timeout_sec is not None else self.config.http_timeout_sec
        url = self.config.chat_completions_url()
        headers = self._build_headers(worker_id)
        raw = self._request_json(url, "POST", headers, payload, eff_timeout)

        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("Response missing 'choices': %s" % json.dumps(raw, ensure_ascii=False)[:400])

        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}

        return {
            "content": message.get("content") or "",
            "reasoning_content": message.get("reasoning_content"),
            "tool_calls": message.get("tool_calls") or [],
            "finish_reason": first.get("finish_reason") or "",
            "usage": {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            },
        }

    def health_check(self) -> Dict[str, Any]:
        self.config.validate_for_call()
        headers = self._build_headers("w_healthcheck")
        models_probe: Dict[str, Any] = {"ok": False}
        t0 = time.monotonic()
        try:
            mdata = self._request_json(
                self.config.models_url(),
                "GET",
                headers,
                None,
                min(self.config.http_timeout_sec, 15.0),
            )
            model_ids = [
                str(item.get("id"))
                for item in (mdata.get("data") or [])
                if isinstance(item, dict) and item.get("id")
            ]
            models_probe = {
                "ok": True,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "model_listed": self.config.model in model_ids,
                "sample_models": model_ids[:10],
            }
        except Exception as exc:
            models_probe = {
                "ok": False,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "error": str(exc),
            }

        t1 = time.monotonic()
        chat_probe: Dict[str, Any] = {"ok": False}
        try:
            payload = {
                "model": self.config.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 16,
                "temperature": 0.0,
            }
            if self.config.extra_body:
                payload = _deep_merge(payload, self.config.extra_body)
            resp = self._request_json(
                self.config.chat_completions_url(),
                "POST",
                headers,
                payload,
                min(self.config.http_timeout_sec, 30.0),
            )
            choices = resp.get("choices") or []
            msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
            chat_probe = {
                "ok": True,
                "latency_ms": round((time.monotonic() - t1) * 1000, 1),
                "reply_preview": str(msg.get("content") or "")[:80],
            }
        except Exception as exc:
            chat_probe = {
                "ok": False,
                "latency_ms": round((time.monotonic() - t1) * 1000, 1),
                "error": str(exc),
            }

        return {
            "ok": bool(chat_probe.get("ok")),
            "models_probe": models_probe,
            "chat_probe": chat_probe,
        }

    def list_models(self, timeout_sec: float = 10.0) -> Dict[str, Any]:
        try:
            self.config.validate_for_call()
            headers = self._build_headers("w_list_models")
            mdata = self._request_json(
                self.config.models_url(),
                "GET",
                headers,
                None,
                min(self.config.http_timeout_sec, timeout_sec),
            )
            ids = sorted(
                {
                    str(item.get("id")).strip()
                    for item in (mdata.get("data") or [])
                    if isinstance(item, dict) and item.get("id")
                }
            )
            worker_hints = ("qwen", "flash", "mini", "haiku", "coder", "worker", "small", "lite")
            recommended = [m for m in ids if any(k in m.lower() for k in worker_hints)]
            return {
                "ok": True,
                "current_model": self.config.model,
                "models": ids,
                "recommended_workers": recommended,
            }
        except Exception as exc:
            return {
                "ok": False,
                "current_model": self.config.model,
                "models": [],
                "recommended_workers": [],
                "error": str(exc),
            }
