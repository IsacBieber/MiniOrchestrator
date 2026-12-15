"""Configuration management & cross-Harness credential auto-discovery (pure Python stdlib)."""

from __future__ import annotations

import getpass
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

_VALID_MODES = ("manual", "ask", "auto", "off")


def _parse_mode(val: Any, default: str = "manual") -> str:
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _VALID_MODES:
            return low
    return default


def _parse_thinking_pref(val: Any, default: Union[str, bool] = "auto") -> Union[str, bool]:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        if low == "auto":
            return "auto"
    return default


def _env_first_with_name(*names: str) -> Tuple[str, str]:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip(), name
    return "", ""


def _env_first(*names: str, default: str = "") -> str:
    val, _ = _env_first_with_name(*names)
    return val if val else default


def _parse_bool(val: str, default: bool) -> bool:
    if not val:
        return default
    low = val.strip().lower()
    if low in ("0", "false", "no", "off"):
        return False
    if low in ("1", "true", "yes", "on"):
        return True
    return default


def _parse_int(val: str, default: int, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    if not val:
        return default
    try:
        parsed = int(val.strip())
    except ValueError:
        return default
    if min_val is not None:
        parsed = max(min_val, parsed)
    if max_val is not None:
        parsed = min(max_val, parsed)
    return parsed


def _parse_float(val: str, default: float, min_val: Optional[float] = None) -> float:
    if not val:
        return default
    try:
        parsed = float(val.strip())
    except ValueError:
        return default
    if min_val is not None:
        parsed = max(min_val, parsed)
    return parsed


def _parse_json_dict(val: str, env_name: str) -> Dict[str, Any]:
    if not val:
        return {}
    try:
        parsed = json.loads(val)
    except json.JSONDecodeError as exc:
        print(
            "[MiniOrchestrator] Warning: invalid JSON in %s (%s); ignoring." % (env_name, exc),
            file=sys.stderr,
        )
        return {}
    if not isinstance(parsed, dict):
        print(
            "[MiniOrchestrator] Warning: %s must be a JSON object; ignoring." % env_name,
            file=sys.stderr,
        )
        return {}
    return parsed


def _parse_str_list(val: str) -> List[str]:
    if not val:
        return []
    stripped = val.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in stripped.split(",") if part.strip()]


def _normalize_base_url(url: str, anthropic_style: bool = False) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    if anthropic_style:
        parsed = urllib.parse.urlparse(cleaned)
        path = parsed.path.rstrip("/")
        if not path.endswith("/v1") and not path.endswith("/chat/completions") and "/v1/" not in path:
            cleaned = cleaned + "/v1"
    return cleaned


def _url_netloc(url: str) -> str:
    if not url:
        return ""
    return urllib.parse.urlparse(url).netloc.lower()


def _resolve_opencode_secret(val: Any) -> str:
    if not isinstance(val, str):
        return ""
    stripped = val.strip()
    m = re.match(r"^\{env:([A-Za-z_][A-Za-z0-9_]*)\}$", stripped)
    if m:
        return os.environ.get(m.group(1), "").strip()
    return stripped


def _strip_jsonc(text: str) -> str:
    """Strip // line comments, /* */ block comments, and trailing commas while preserving strings."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_str = False
    escaped = False

    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in ("\n", "\r"):
                i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue

        out.append(ch)
        i += 1

    cleaned = "".join(out)
    # Remove trailing commas before } or ] outside strings
    final: List[str] = []
    in_str = False
    escaped = False
    m = len(cleaned)
    j = 0
    while j < m:
        ch = cleaned[j]
        if in_str:
            final.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            j += 1
            continue
        if ch == '"':
            in_str = True
            final.append(ch)
            j += 1
            continue
        if ch == ",":
            k = j + 1
            while k < m and cleaned[k] in " \t\r\n":
                k += 1
            if k < m and cleaned[k] in ("}", "]"):
                j += 1
                continue
        final.append(ch)
        j += 1

    return "".join(final)


def _read_json_file(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as fh:
            raw = fh.read().decode("utf-8", errors="replace")
        data = json.loads(_strip_jsonc(raw))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _scan_harness_candidates(home: str, use_appdata: bool) -> List[Tuple[str, str, str, str]]:
    """Return list of (source_label, base_url, api_key, optional_model)."""
    candidates: List[Tuple[str, str, str, str]] = []

    # 1. ~/.mini_orchestrator.json
    mini_cfg = _read_json_file(os.path.join(home, ".mini_orchestrator.json"))
    if mini_cfg:
        bu = _normalize_base_url(str(mini_cfg.get("base_url") or ""))
        ak = str(mini_cfg.get("api_key") or "").strip()
        md = str(mini_cfg.get("model") or "").strip()
        if bu or ak:
            candidates.append(("~/.mini_orchestrator.json", bu, ak, md))

    # 2. Claude Code: ~/.claude/settings.local.json -> ~/.claude/settings.json
    for fname in ("settings.local.json", "settings.json"):
        label = "~/.claude/%s" % fname
        cdata = _read_json_file(os.path.join(home, ".claude", fname))
        if cdata and isinstance(cdata.get("env"), dict):
            cenv = cdata["env"]
            bu = _normalize_base_url(str(cenv.get("ANTHROPIC_BASE_URL") or ""), anthropic_style=True)
            ak = str(cenv.get("ANTHROPIC_AUTH_TOKEN") or cenv.get("ANTHROPIC_API_KEY") or "").strip()
            if bu or ak:
                candidates.append((label, bu, ak, ""))

    # 3. OpenCode: ~/.config/opencode/opencode.jsonc|.json (or %APPDATA%/opencode/...) + auth.json
    oc_auth = _read_json_file(os.path.join(home, ".local", "share", "opencode", "auth.json")) or {}
    oc_paths: List[Tuple[str, str]] = [
        ("~/.config/opencode/opencode.jsonc", os.path.join(home, ".config", "opencode", "opencode.jsonc")),
        ("~/.config/opencode/opencode.json", os.path.join(home, ".config", "opencode", "opencode.json")),
    ]
    if use_appdata:
        appdata = os.environ.get("APPDATA", "")
        if appdata:
            oc_paths.append(("%APPDATA%/opencode/opencode.jsonc", os.path.join(appdata, "opencode", "opencode.jsonc")))
            oc_paths.append(("%APPDATA%/opencode/opencode.json", os.path.join(appdata, "opencode", "opencode.json")))

    for label, oc_path in oc_paths:
        odata = _read_json_file(oc_path)
        if not odata or not isinstance(odata.get("provider"), dict):
            continue
        providers = odata["provider"]
        # Prefer providers mentioning litellm/openai/local first
        ordered_keys = sorted(
            providers.keys(),
            key=lambda k: (
                0 if any(tag in str(k).lower() for tag in ("litellm", "openai", "company", "internal")) else 1,
                str(k),
            ),
        )
        for pid in ordered_keys:
            pobj = providers.get(pid)
            if not isinstance(pobj, dict):
                continue
            opts = pobj.get("options") if isinstance(pobj.get("options"), dict) else {}
            bu = _normalize_base_url(_resolve_opencode_secret(opts.get("baseURL") or opts.get("base_url") or ""))
            ak = _resolve_opencode_secret(opts.get("apiKey") or opts.get("api_key") or "")
            if not ak and isinstance(oc_auth.get(pid), dict):
                ak = str(oc_auth[pid].get("key") or "").strip()
            if bu or ak:
                candidates.append((label, bu, ak, ""))

    # 4. Codex: ~/.codex/config.toml + ~/.codex/auth.json
    codex_toml = os.path.join(home, ".codex", "config.toml")
    codex_auth = _read_json_file(os.path.join(home, ".codex", "auth.json")) or {}
    codex_bu = ""
    if os.path.isfile(codex_toml):
        try:
            with open(codex_toml, "rb") as fh:
                toml_text = fh.read().decode("utf-8", errors="replace")
            m_url = re.search(
                r'^\s*(?:openai_base_url|base_url)\s*=\s*["\']([^"\']+)["\']',
                toml_text,
                flags=re.MULTILINE,
            )
            if m_url:
                codex_bu = _normalize_base_url(m_url.group(1))
        except Exception:
            pass
    codex_ak = str(codex_auth.get("OPENAI_API_KEY") or "").strip()
    if codex_bu or codex_ak:
        candidates.append(("~/.codex/config.toml", codex_bu, codex_ak, ""))

    return candidates


def _resolve_user_id() -> str:
    explicit = os.environ.get("MINI_ORCH_USER", "").strip()
    if explicit:
        return explicit
    try:
        proc = subprocess.run(
            ["git", "config", "user.email"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0:
            email = proc.stdout.decode("utf-8", errors="replace").strip()
            if email:
                return email
    except Exception:
        pass
    try:
        return getpass.getuser() or ""
    except Exception:
        return ""


@dataclass
class Config:
    base_url: str = ""
    api_key: str = ""
    model: str = "qwen-worker"
    default_workspace: str = ""
    max_steps: int = 12
    hard_max_steps: int = 30
    timeout_sec: float = 300.0
    http_timeout_sec: float = 90.0
    cmd_timeout_sec: float = 60.0
    temperature: float = 0.2
    max_tokens: int = 4096
    preserve_reasoning: bool = True
    extra_body: Dict[str, Any] = field(default_factory=dict)
    extra_headers: Dict[str, Any] = field(default_factory=dict)
    session_dir: str = ""
    max_sessions: int = 50
    max_diff_chars: int = 12000
    max_tool_output_chars: int = 8000
    extra_blocked_cmds: List[str] = field(default_factory=list)
    auto_discover: bool = True
    credential_source: str = "env"
    user_id: str = ""
    mode: str = "manual"
    default_thinking: Union[str, bool] = "auto"
    prefs_path: str = ""
    debug: bool = False

    @classmethod
    def from_env(cls, home_dir: Optional[str] = None) -> "Config":
        eff_home = home_dir if home_dir is not None else os.path.expanduser("~")
        prefs_path = _env_first(
            "MINI_ORCH_PREFS_PATH",
            default=os.path.join(eff_home, ".mini_orchestrator.json"),
        )
        prefs_data = _read_json_file(prefs_path) or {}

        session_dir = _env_first(
            "MINI_ORCH_SESSION_DIR",
            default=os.path.join(tempfile.gettempdir(), "mini_orchestrator_sessions"),
        )
        auto_discover = _parse_bool(os.environ.get("MINI_ORCH_AUTO_DISCOVER", ""), True)

        raw_url, url_env = _env_first_with_name(
            "MINI_ORCH_BASE_URL", "LITELLM_BASE_URL", "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"
        )
        base_url = _normalize_base_url(raw_url, anthropic_style=(url_env == "ANTHROPIC_BASE_URL"))

        api_key, key_env = _env_first_with_name(
            "MINI_ORCH_API_KEY",
            "LITELLM_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_API_KEY",
        )

        # Persisted user preferences take priority over env defaults for model/mode/thinking
        pref_model = str(prefs_data.get("model") or "").strip()
        env_model, model_env = _env_first_with_name("MINI_ORCH_MODEL", "WORKER_MODEL")
        model = pref_model or env_model or "qwen-worker"

        raw_pref_mode = prefs_data.get("mode")
        if isinstance(raw_pref_mode, str) and raw_pref_mode.strip().lower() in _VALID_MODES:
            mode = raw_pref_mode.strip().lower()
        else:
            mode = _parse_mode(os.environ.get("MINI_ORCH_MODE", ""), default="manual")

        if "thinking" in prefs_data:
            default_thinking = _parse_thinking_pref(prefs_data.get("thinking"), default="auto")
        else:
            default_thinking = _parse_thinking_pref(os.environ.get("MINI_ORCH_THINKING", ""), default="auto")

        sources: List[str] = []
        if url_env or key_env:
            sources.append("env")

        if auto_discover and (not base_url or not api_key):
            candidates = _scan_harness_candidates(eff_home, use_appdata=(home_dir is None))

            if not base_url and not api_key:
                chosen = next((c for c in candidates if c[1] and c[2]), None)
                if chosen is None:
                    chosen = next((c for c in candidates if c[1]), None)
                if chosen is not None:
                    base_url = chosen[1]
                    api_key = chosen[2]
                    if not pref_model and not model_env and chosen[3]:
                        model = chosen[3]
                    sources.append(chosen[0])
            elif base_url and not api_key:
                target_host = _url_netloc(base_url)
                chosen = next(
                    (c for c in candidates if c[2] and c[1] and _url_netloc(c[1]) == target_host),
                    None,
                )
                if chosen is None:
                    chosen = next((c for c in candidates if c[2]), None)
                if chosen is not None:
                    api_key = chosen[2]
                    sources.append(chosen[0])
            elif api_key and not base_url:
                chosen = next((c for c in candidates if c[1]), None)
                if chosen is not None:
                    base_url = chosen[1]
                    if not pref_model and not model_env and chosen[3]:
                        model = chosen[3]
                    sources.append(chosen[0])

        credential_source = " + ".join(sources) if sources else "none"

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            default_workspace=_env_first("MINI_ORCH_WORKSPACE"),
            max_steps=_parse_int(os.environ.get("MINI_ORCH_MAX_STEPS", ""), 12, 1, 30),
            hard_max_steps=30,
            timeout_sec=_parse_float(os.environ.get("MINI_ORCH_TIMEOUT_SEC", ""), 300.0, 5.0),
            http_timeout_sec=_parse_float(os.environ.get("MINI_ORCH_HTTP_TIMEOUT_SEC", ""), 90.0, 2.0),
            cmd_timeout_sec=_parse_float(os.environ.get("MINI_ORCH_CMD_TIMEOUT_SEC", ""), 60.0, 1.0),
            temperature=_parse_float(os.environ.get("MINI_ORCH_TEMPERATURE", ""), 0.2, 0.0),
            max_tokens=_parse_int(os.environ.get("MINI_ORCH_MAX_TOKENS", ""), 4096, 1, 65536),
            preserve_reasoning=_parse_bool(os.environ.get("MINI_ORCH_PRESERVE_REASONING", ""), True),
            extra_body=_parse_json_dict(os.environ.get("MINI_ORCH_EXTRA_BODY", ""), "MINI_ORCH_EXTRA_BODY"),
            extra_headers=_parse_json_dict(
                os.environ.get("MINI_ORCH_EXTRA_HEADERS", ""), "MINI_ORCH_EXTRA_HEADERS"
            ),
            session_dir=session_dir,
            max_sessions=50,
            max_diff_chars=12000,
            max_tool_output_chars=8000,
            extra_blocked_cmds=_parse_str_list(os.environ.get("MINI_ORCH_EXTRA_BLOCKED_CMDS", "")),
            auto_discover=auto_discover,
            credential_source=credential_source,
            user_id=_resolve_user_id(),
            mode=mode,
            default_thinking=default_thinking,
            prefs_path=prefs_path,
            debug=_parse_bool(os.environ.get("MINI_ORCH_DEBUG", ""), False),
        )

    def masked_api_key(self) -> str:
        if not self.api_key:
            return "<empty>"
        if len(self.api_key) <= 10:
            return "***"
        return "%s...%s" % (self.api_key[:6], self.api_key[-4:])

    def chat_completions_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def models_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")]
        return base + "/models"

    def validate_for_call(self) -> None:
        if not self.base_url:
            raise ValueError(
                "Missing worker base URL. Set MINI_ORCH_BASE_URL (or LITELLM_BASE_URL / OPENAI_BASE_URL / "
                "ANTHROPIC_BASE_URL), or configure an existing Harness (~/.claude/settings.json, "
                "~/.config/opencode/opencode.json, ~/.codex/config.toml, ~/.mini_orchestrator.json)."
            )

    def log_debug(self, msg: str) -> None:
        if self.debug:
            print("[MiniOrchestrator] %s" % msg, file=sys.stderr, flush=True)


def save_user_prefs(
    config: Config,
    model: Optional[str] = None,
    mode: Optional[str] = None,
    thinking: Any = None,
) -> Dict[str, Any]:
    """Persist user worker preferences (model, mode, thinking) without touching API keys."""
    path = config.prefs_path or os.path.join(os.path.expanduser("~"), ".mini_orchestrator.json")
    existing = _read_json_file(path)
    if existing is None:
        if os.path.isfile(path):
            raise ValueError("Existing preferences file is not valid JSON: %s" % path)
        data: Dict[str, Any] = {}
    else:
        data = existing

    if model is not None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("'model' must be a non-empty string.")
        data["model"] = model.strip()

    if mode is not None:
        if not isinstance(mode, str) or mode.strip().lower() not in _VALID_MODES:
            raise ValueError("Invalid mode %r; expected one of %s." % (mode, _VALID_MODES))
        data["mode"] = mode.strip().lower()

    if thinking is not None:
        if isinstance(thinking, bool):
            data["thinking"] = thinking
        elif isinstance(thinking, str) and thinking.strip().lower() in ("auto", "true", "false"):
            low = thinking.strip().lower()
            data["thinking"] = "auto" if low == "auto" else (low == "true")
        else:
            raise ValueError("Invalid thinking %r; expected 'auto', true, or false." % thinking)

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    os.replace(tmp, path)
    return data
