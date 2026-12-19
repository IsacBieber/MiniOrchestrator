"""Optional server-owned tools for clients that only send text.

The administrator supplies trusted async functions in Python. Never resolve a
callable, network location, principal or filesystem root from a model message.
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
import json
from typing import Awaitable, Callable, Iterable, List

from mini_orchestrator.history import RECALL
from mini_orchestrator.session_store import OrchestratorSession, SessionConflict
from mini_orchestrator.tool_policy import VIRTUAL_TOOL_NAMES


@dataclass(frozen=True)
class ToolContext:
    """Opaque correlation identifiers. An adapter must enforce its own permissions."""

    scope: str
    task_id: str
    call_id: str
    phase: str


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class GatewayTool:
    """Register only bounded, idempotent operations. Each callback validates its arguments."""

    name: str
    description: str
    parameters: dict
    invoke: Callable[[ToolContext, dict], Awaitable[ToolResult]]
    read_only: bool = False
    parallel_safe: bool = False


class GatewayTools:
    def __init__(self, tools: Iterable[GatewayTool]):
        self._tools = {}
        for tool in tools:
            name = tool.name
            if (
                not name
                or name != name.strip()
                or name in VIRTUAL_TOOL_NAMES
                or name == RECALL
                or name in self._tools
                or not callable(tool.invoke)
            ):
                raise ValueError("Invalid, duplicate or reserved gateway tool: %r" % name)
            if tool.parallel_safe and not tool.read_only:
                raise ValueError("Parallel gateway tools must be explicitly read-only")
            self._tools[name] = tool

    def __bool__(self) -> bool:
        return bool(self._tools)

    @staticmethod
    def _allowed(tool: GatewayTool, phase: str, direct: bool) -> bool:
        return phase == "EXECUTE" or (phase == "PLAN" and (direct or tool.read_only is True))

    def available(self, phase: str, direct: bool) -> List[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": copy.deepcopy(t.parameters),
                },
            }
            for t in self._tools.values()
            if self._allowed(t, phase, direct)
        ]

    def batches(self, calls: List[dict], limit: int) -> Iterable[List[dict]]:
        """Only adjacent, explicitly independent reads may overlap. Any other call is a barrier."""
        batch = []
        for call in calls:
            tool = self._tools.get(call["function"]["name"])
            if tool and tool.read_only is True and tool.parallel_safe is True:
                batch.append(call)
                if len(batch) >= limit:
                    yield batch
                    batch = []
                continue
            if batch:
                yield batch
                batch = []
            yield [call]
        if batch:
            yield batch

    async def run_batch(
        self, session: OrchestratorSession, batch: List[dict], direct: bool, timeout: float
    ) -> List[dict]:
        if len(batch) == 1:
            return [await self.invoke(session, batch[0], direct, timeout)]
        tasks = [asyncio.create_task(self.invoke(session, call, direct, timeout)) for call in batch]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def invoke(self, session: OrchestratorSession, call: dict, direct: bool, timeout: float) -> dict:
        fn = call["function"]
        tool = self._tools.get(fn["name"])
        if not tool or not self._allowed(tool, session.state, direct):
            raise SessionConflict("该网关工具不在本阶段的允许范围内。")
        context = ToolContext(session.scope, session.task_id, call["id"], session.state)
        try:
            args = json.loads(fn["arguments"])
            result = await asyncio.wait_for(tool.invoke(context, args), timeout)
            if not isinstance(result, ToolResult) or not isinstance(result.content, str):
                raise TypeError("Invalid gateway tool response")
        except Exception as error:
            # An exception can occur after the adapter performed an action.
            # Do not retry it or expose raw exceptions/credentials to the model.
            raise SessionConflict("网关工具未正常返回，请核对执行状态，未自动重试。") from error
        content = ("ERROR: " if result.is_error else "") + result.content
        return {"role": "tool", "tool_call_id": call["id"], "content": content}
