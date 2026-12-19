"""Optional replacement for mini_orchestrator.provider.handler.

This example can normalize a JSON document entirely at the gateway. It has no
filesystem, command, network or database permissions. Put this file on the
Proxy's import path and use custom_handler: gateway_handler.handler to try it.
"""

import json

from mini_orchestrator.config import OrchestratorConfig
from mini_orchestrator.gateway_tools import GatewayTool, ToolContext, ToolResult
from mini_orchestrator.provider import MiniOrchestratorHandler


async def normalize_json(context: ToolContext, args: dict) -> ToolResult:
    document = args.get("document")
    if set(args) != {"document"} or not isinstance(document, str) or len(document) > 32_768:
        return ToolResult("Provide one JSON string, up to 32768 characters.", is_error=True)
    try:
        value = json.loads(document)
        normalized = json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    except (ValueError, RecursionError):
        return ToolResult("Invalid or excessively nested JSON.", is_error=True)
    return ToolResult(normalized)


config = OrchestratorConfig.from_env()
config.gateway_only = True  # Ignore client tool definitions even when an IDE attaches them automatically.
handler = MiniOrchestratorHandler(
    config=config,
    gateway_tools=[
        GatewayTool(
            name="normalize_json",
            description="Parse a JSON document and return compact JSON with sorted keys.",
            parameters={
                "type": "object",
                "properties": {"document": {"type": "string"}},
                "required": ["document"],
                "additionalProperties": False,
            },
            invoke=normalize_json,
        ),
    ],
)
