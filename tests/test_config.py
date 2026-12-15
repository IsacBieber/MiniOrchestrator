"""Tests for credential auto-discovery, URL normalization, masking, and user attribution."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from typing import Dict, Iterator

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mini_orchestrator.config import Config, _strip_jsonc, save_user_prefs  # noqa: E402

_CRED_ENV_KEYS = (
    "MINI_ORCH_BASE_URL",
    "LITELLM_BASE_URL",
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "MINI_ORCH_API_KEY",
    "LITELLM_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "MINI_ORCH_MODEL",
    "WORKER_MODEL",
    "MINI_ORCH_MODE",
    "MINI_ORCH_THINKING",
    "MINI_ORCH_PREFS_PATH",
    "MINI_ORCH_AUTO_DISCOVER",
    "MINI_ORCH_USER",
)


@contextmanager
def _clean_env(overrides: Dict[str, str]) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in set(_CRED_ENV_KEYS) | set(overrides.keys())}
    try:
        for k in _CRED_ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in overrides.items():
            os.environ[k] = v
        yield
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


class TestConfigAutoDiscover(unittest.TestCase):
    def test_anthropic_env_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as fake_home:
            with _clean_env(
                {
                    "ANTHROPIC_BASE_URL": "http://litellm.internal:4000/",
                    "ANTHROPIC_AUTH_TOKEN": "sk-anthropic-1234567890",
                    "MINI_ORCH_USER": "alice@corp.local",
                }
            ):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.base_url, "http://litellm.internal:4000/v1")
                self.assertEqual(cfg.chat_completions_url(), "http://litellm.internal:4000/v1/chat/completions")
                self.assertEqual(cfg.models_url(), "http://litellm.internal:4000/v1/models")
                self.assertEqual(cfg.api_key, "sk-anthropic-1234567890")
                self.assertEqual(cfg.credential_source, "env")
                self.assertEqual(cfg.user_id, "alice@corp.local")
                self.assertEqual(cfg.masked_api_key(), "sk-ant...7890")
                self.assertNotIn("123456", cfg.masked_api_key())

    def test_discover_claude_settings_json(self) -> None:
        with tempfile.TemporaryDirectory() as fake_home:
            claude_dir = os.path.join(fake_home, ".claude")
            os.makedirs(claude_dir)
            with open(os.path.join(claude_dir, "settings.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "env": {
                            "ANTHROPIC_BASE_URL": "http://litellm.corp:4000",
                            "ANTHROPIC_AUTH_TOKEN": "sk-claude-reuse-9999",
                        }
                    },
                    fh,
                )
            with _clean_env({}):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.base_url, "http://litellm.corp:4000/v1")
                self.assertEqual(cfg.api_key, "sk-claude-reuse-9999")
                self.assertEqual(cfg.credential_source, "~/.claude/settings.json")

    def test_discover_opencode_with_env_placeholder_and_auth_json(self) -> None:
        with tempfile.TemporaryDirectory() as fake_home:
            oc_dir = os.path.join(fake_home, ".config", "opencode")
            auth_dir = os.path.join(fake_home, ".local", "share", "opencode")
            os.makedirs(oc_dir)
            os.makedirs(auth_dir)
            with open(os.path.join(oc_dir, "opencode.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "provider": {
                            "litellm": {
                                "options": {
                                    "baseURL": "http://oc.litellm:4000/v1",
                                    "apiKey": "{env:CORP_OC_KEY}",
                                }
                            }
                        }
                    },
                    fh,
                )
            with _clean_env({"CORP_OC_KEY": "sk-oc-env-key"}):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.base_url, "http://oc.litellm:4000/v1")
                self.assertEqual(cfg.api_key, "sk-oc-env-key")
                self.assertEqual(cfg.credential_source, "~/.config/opencode/opencode.json")

            # Fallback to auth.json when apiKey omitted in opencode.json
            with open(os.path.join(oc_dir, "opencode.json"), "w", encoding="utf-8") as fh:
                json.dump({"provider": {"litellm": {"options": {"baseURL": "http://oc.litellm:4000/v1"}}}}, fh)
            with open(os.path.join(auth_dir, "auth.json"), "w", encoding="utf-8") as fh:
                json.dump({"litellm": {"key": "sk-oc-auth-json"}}, fh)
            with _clean_env({}):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.api_key, "sk-oc-auth-json")

    def test_discover_codex_toml_and_host_matched_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as fake_home:
            claude_dir = os.path.join(fake_home, ".claude")
            codex_dir = os.path.join(fake_home, ".codex")
            os.makedirs(claude_dir)
            os.makedirs(codex_dir)

            with open(os.path.join(claude_dir, "settings.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {"env": {"ANTHROPIC_BASE_URL": "http://other-host:4000", "ANTHROPIC_AUTH_TOKEN": "sk-other"}},
                    fh,
                )
            with open(os.path.join(codex_dir, "config.toml"), "w", encoding="utf-8") as fh:
                fh.write('model = "gpt-6"\nopenai_base_url = "http://codex-host:4000/v1"\n')
            with open(os.path.join(codex_dir, "auth.json"), "w", encoding="utf-8") as fh:
                json.dump({"OPENAI_API_KEY": "sk-codex-match"}, fh)

            # When MINI_ORCH_BASE_URL matches codex-host, pick codex key over claude key
            with _clean_env({"MINI_ORCH_BASE_URL": "http://codex-host:4000/v1"}):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.api_key, "sk-codex-match")
                self.assertEqual(cfg.credential_source, "env + ~/.codex/config.toml")

            # Disable auto-discover completely
            with _clean_env({"MINI_ORCH_AUTO_DISCOVER": "false"}):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.base_url, "")
                self.assertEqual(cfg.api_key, "")
                self.assertEqual(cfg.credential_source, "none")

    def test_jsonc_stripping_and_opencode_jsonc_discovery(self) -> None:
        raw_jsonc = """{
  // Line comment with http://ignore.me
  /* Multi-line
     comment */
  "provider": {
    "litellm": {
      "options": {
        "baseURL": "http://oc.jsonc:4000/v1", // trailing comment
        "apiKey": "sk-jsonc-key",
      },
    },
  },
}
"""
        stripped = _strip_jsonc(raw_jsonc)
        parsed = json.loads(stripped)
        self.assertEqual(parsed["provider"]["litellm"]["options"]["baseURL"], "http://oc.jsonc:4000/v1")

        with tempfile.TemporaryDirectory() as fake_home:
            oc_dir = os.path.join(fake_home, ".config", "opencode")
            os.makedirs(oc_dir)
            with open(os.path.join(oc_dir, "opencode.jsonc"), "w", encoding="utf-8") as fh:
                fh.write(raw_jsonc)
            with _clean_env({}):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.base_url, "http://oc.jsonc:4000/v1")
                self.assertEqual(cfg.api_key, "sk-jsonc-key")
                self.assertEqual(cfg.credential_source, "~/.config/opencode/opencode.jsonc")

    def test_short_api_key_masking(self) -> None:
        cfg_empty = Config(api_key="")
        self.assertEqual(cfg_empty.masked_api_key(), "<empty>")
        cfg_short = Config(api_key="shortkey")
        self.assertEqual(cfg_short.masked_api_key(), "***")

    def test_save_user_prefs_priority_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as fake_home:
            prefs_file = os.path.join(fake_home, ".mini_orchestrator.json")
            with open(prefs_file, "w", encoding="utf-8") as fh:
                json.dump({"base_url": "http://saved:4000/v1", "api_key": "sk-saved-12345"}, fh)

            with _clean_env({"MINI_ORCH_MODEL": "env-default-model", "MINI_ORCH_MODE": "ask"}):
                cfg = Config.from_env(home_dir=fake_home)
                self.assertEqual(cfg.mode, "ask")
                self.assertEqual(cfg.model, "env-default-model")

                save_user_prefs(cfg, model="Qwen4-35B-A3B", mode="auto", thinking=False)
                reloaded = Config.from_env(home_dir=fake_home)
                # Saved prefs override env defaults while keeping existing base_url/api_key intact
                self.assertEqual(reloaded.model, "Qwen4-35B-A3B")
                self.assertEqual(reloaded.mode, "auto")
                self.assertIs(reloaded.default_thinking, False)
                self.assertEqual(reloaded.base_url, "http://saved:4000/v1")
                self.assertEqual(reloaded.api_key, "sk-saved-12345")

                with self.assertRaises(ValueError):
                    save_user_prefs(cfg, mode="bogus")
                with self.assertRaises(ValueError):
                    save_user_prefs(cfg, model="   ")


if __name__ == "__main__":
    unittest.main()
