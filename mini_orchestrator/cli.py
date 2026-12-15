"""CLI entry point for MiniOrchestrator (MCP stdio server + --check probe)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from mini_orchestrator import __version__
from mini_orchestrator.config import Config
from mini_orchestrator.llm_client import LLMClient
from mini_orchestrator.mcp_server import MCPServer


def _run_check(config: Config) -> int:
    print("MiniOrchestrator v%s connectivity check" % __version__)
    print("  base_url: %s" % (config.base_url or "<MISSING>"))
    print("  model:    %s" % config.model)
    print("  mode:     %s" % config.mode)
    print("  api_key:  %s" % config.masked_api_key())
    print("  source:   %s" % config.credential_source)
    print("  user:     %s" % (config.user_id or "<none>"))
    print("  prefs:    %s" % config.prefs_path)

    try:
        config.validate_for_call()
    except ValueError as exc:
        print("FAIL: %s" % exc, file=sys.stderr)
        return 2

    client = LLMClient(config)
    result = client.health_check()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mini-orchestrator",
        description="Zero-dependency MCP server + skill for Brain/Worker orchestration via LiteLLM.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check LiteLLM connectivity, authentication, and worker model availability.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print MiniOrchestrator version and exit.",
    )
    args = parser.parse_args(argv)

    if args.version:
        print("mini-orchestrator %s" % __version__)
        return 0

    config = Config.from_env()
    if args.check:
        return _run_check(config)

    server = MCPServer(config)
    server.serve_forever()
    return 0
