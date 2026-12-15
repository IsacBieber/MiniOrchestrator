"""Tests for config parsing, model pairs, read-only tool filtering, sanitization, and error detection."""

from __future__ import annotations

import os
import sys
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mini_orchestrator.config import OrchestratorConfig, parse_model_pair  # noqa: E402
from mini_orchestrator.session_store import OrchestratorSession, derive_session_id  # noqa: E402
from mini_orchestrator.tool_policy import (  # noqa: E402
    VIRTUAL_ESCALATE,
    VIRTUAL_EXIT_PLAN,
    build_tools_for_role,
    detect_tool_result_errors,
    is_readonly_tool,
    prepare_messages_for_role,
)


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


class TestToolPolicyAndConfig(unittest.TestCase):
    def test_parse_model_pair_and_presets(self) -> None:
        presets = {"orchestrator": ("deepseek-brain", "qwen-worker")}
        self.assertEqual(parse_model_pair("mini_orchestrator/orchestrator", presets), ("deepseek-brain", "qwen-worker"))
        self.assertEqual(parse_model_pair("mini_orchestrator/orch/ds+qwen35b", presets), ("ds", "qwen35b"))
        self.assertEqual(parse_model_pair("ds-v4+qwen4-35b"), ("ds-v4", "qwen4-35b"))
        with self.assertRaises(ValueError):
            parse_model_pair("mini_orchestrator/unknown-single-name", presets)

    def test_readonly_filtering_across_harnesses(self) -> None:
        readonly_names = [
            "Read",
            "Grep",
            "Glob",
            "LS",
            "WebFetch",
            "read_file",
            "grep_search",
            "find_by_name",
            "list_dir",
            "view_file",
            "git_diff",
            "git_status",
            "mcp__github__get_issue",
        ]
        write_names = [
            "Edit",
            "Write",
            "Bash",
            "MultiEdit",
            "NotebookEdit",
            "edit_file",
            "write_to_file",
            "replace_file_content",
            "run_command",
            "execute_command",
            "apply_patch",
            "delete_file",
        ]
        for name in readonly_names:
            self.assertTrue(is_readonly_tool(name), msg="Expected read-only: %s" % name)
        for name in write_names:
            self.assertFalse(is_readonly_tool(name), msg="Expected write/exec blocked in PLAN: %s" % name)

        # Custom pattern allowlist
        self.assertTrue(is_readonly_tool("custom_ast_query", extra_readonly_patterns=[r"^custom_ast_"]))

        cfg = OrchestratorConfig()
        all_tools = [_tool("Read"), _tool("Grep"), _tool("Edit"), _tool("Bash")]
        plan_tools = build_tools_for_role(all_tools, role="PLAN", config=cfg)
        plan_names = [t["function"]["name"] for t in plan_tools]
        self.assertEqual(plan_names, ["Read", "Grep", VIRTUAL_EXIT_PLAN])

        exec_tools = build_tools_for_role(all_tools, role="EXECUTE", config=cfg)
        exec_names = [t["function"]["name"] for t in exec_tools]
        self.assertEqual(exec_names, ["Read", "Grep", "Edit", "Bash", VIRTUAL_ESCALATE])

    def test_cross_model_sanitization_and_stale_tool_compression(self) -> None:
        cfg = OrchestratorConfig(keep_recent_tool_results=1, compress_tool_chars=300)
        sess = OrchestratorSession(
            session_id="s_1",
            planner_model="deepseek",
            executor_model="qwen",
            state="PLAN",
            active_plan="Update foo.py",
            last_model_used="qwen",
        )
        old_huge = "LINE\n" * 200
        recent_err = "exit_code=1\nAssertionError: expected 5 got 4"
        msgs = [
            {"role": "system", "content": "Base system"},
            {"role": "user", "content": "Fix bug"},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "secret"}, {"type": "text", "text": "Checking"}],
                "reasoning_content": "foreign chain of thought",
            },
            {"role": "tool", "tool_call_id": "t1", "content": old_huge},
            {"role": "tool", "tool_call_id": "t2", "content": recent_err},
        ]

        prepared = prepare_messages_for_role(
            msgs,
            role="PLAN",
            target_model="deepseek",
            session=sess,
            config=cfg,
            escalation_reason="Repeated test failure",
        )
        # Original list untouched
        self.assertEqual(len(msgs[3]["content"]), len(old_huge))
        # Foreign thinking & reasoning_content stripped
        self.assertNotIn("reasoning_content", prepared[2])
        self.assertEqual(prepared[2]["content"], [{"type": "text", "text": "Checking"}])
        # Old tool output compressed, recent kept intact
        self.assertIn("compressed", prepared[3]["content"])
        self.assertEqual(prepared[4]["content"], recent_err)
        # Escalation context injected into system message
        self.assertIn("Repeated test failure", prepared[0]["content"])

    def test_error_detection_and_session_scoping(self) -> None:
        has_err, sig1 = detect_tool_result_errors(
            [
                {"role": "assistant", "content": ""},
                {"role": "tool", "content": "pytest failed\nAssertionError: boom in 0.42s at 0x7fff12"},
            ]
        )
        self.assertTrue(has_err)
        _, sig2 = detect_tool_result_errors(
            [
                {"role": "assistant", "content": ""},
                {"role": "tool", "content": "pytest failed\nAssertionError: boom in 1.19s at 0xdeadbeef"},
            ]
        )
        self.assertEqual(sig1, sig2)

        no_err, _ = detect_tool_result_errors(
            [
                {"role": "assistant", "content": ""},
                {"role": "tool", "content": "3 passed, exit_code=0"},
            ]
        )
        self.assertFalse(no_err)

        sid_a = derive_session_id([{"role": "user", "content": "hi"}], "orch", user="alice")
        sid_b = derive_session_id([{"role": "user", "content": "hi"}], "orch", user="bob")
        self.assertNotEqual(sid_a, sid_b)


if __name__ == "__main__":
    unittest.main()
