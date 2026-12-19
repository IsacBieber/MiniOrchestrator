"""MiniOrchestrator: LiteLLM CustomLLM plugin for Planner + fast Worker orchestration."""

from __future__ import annotations

from mini_orchestrator.config import OrchestratorConfig, parse_model_pair
from mini_orchestrator.engine import OrchestratorEngine
from mini_orchestrator.gateway_tools import GatewayTool, ToolContext, ToolResult
from mini_orchestrator.provider import MiniOrchestratorHandler, handler

__version__ = "0.3.0rc1"

__all__ = [
    "__version__",
    "GatewayTool",
    "ToolContext",
    "ToolResult",
    "OrchestratorConfig",
    "OrchestratorEngine",
    "MiniOrchestratorHandler",
    "handler",
    "parse_model_pair",
]
