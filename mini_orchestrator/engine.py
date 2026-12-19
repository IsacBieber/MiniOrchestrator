"""One control loop for streaming and non-streaming LiteLLM calls."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Iterable, List, Optional, Tuple

from mini_orchestrator import approval
from mini_orchestrator.gateway_tools import GatewayTool, GatewayTools
from mini_orchestrator.history import (
    RECALL,
    RECALL_SCHEMA,
    EvidenceCache,
    ReplayCache,
    ToolHistory,
    model_view,
)
from mini_orchestrator.protocol import (
    _assemble,
    _chunk,
    _extract_choice_message,
    _extract_stream_delta,
    _issue_call_ids,
    _merge_tool_deltas,
    _merge_usage,
    _tc_args,
    _tc_name,
    _tool_chunks,
    _valid_calls,
    reasoning_field,
)
from mini_orchestrator.config import OrchestratorConfig, parse_model_pair
from mini_orchestrator.session_store import (
    OrchestratorSession,
    SessionStore,
    SessionConflict,
    caller_scope,
    derive_session_id,
)
from mini_orchestrator.tool_policy import (
    LEGACY_ESCALATE,
    VIRTUAL_ENTER_PLAN,
    VIRTUAL_EXIT_PLAN,
    VIRTUAL_TOOL_NAMES,
    build_tools_for_role,
    detect_tool_result_errors,
    extract_tool_name,
    has_new_user_turn,
    prepare_messages_for_role,
    verification_key,
)

# Async callback signature:
#   await backend_call(model, messages, tools, stream, extra_headers, extra_body, passthrough_params)
BackendCaller = Callable[
    [str, List[Dict[str, Any]], List[Dict[str, Any]], bool, Dict[str, str], Dict[str, Any], Dict[str, Any]],
    Awaitable[Any],
]


def _feedback(messages: List[dict]) -> List[dict]:
    result = []
    for m in reversed(messages):
        if m.get("role") != "tool":
            break
        result.append(m)
    return result[::-1]


def _previous_ids(messages: List[dict]) -> List[str]:
    """An interruption can follow either a tool request or its result."""
    for m in reversed(messages[:-1]):
        if m.get("role") == "assistant":
            return [str(c["id"]) for c in m.get("tool_calls") or [] if c.get("id")]
        if m.get("role") == "user":
            break
    return []


def _review_trigger(s: OrchestratorSession, results: List[dict], cfg: OrchestratorConfig) -> str:
    for m in results:
        check = s.pending.get(m.get("tool_call_id"))
        if not check:
            continue
        if detect_tool_result_errors([m])[0] or m.get("is_error") is True:
            count = s.failed_checks.get(check, 0) + 1
            s.failed_checks[check] = count
            if count >= cfg.same_error_escalate:
                return "The same verification failed %d times." % count
        else:
            s.failed_checks.pop(check, None)
    failed, sig = detect_tool_result_errors(results)
    if failed:
        s.clean_segment = False
        s.consecutive_tool_errors += 1
        s.same_error_count = s.same_error_count + 1 if sig == s.last_error_sig else 1
        s.last_error_sig = sig
        if s.same_error_count >= cfg.same_error_escalate:
            return "Repeated identical failure (%d times)." % s.same_error_count
        if s.consecutive_tool_errors >= cfg.consecutive_error_escalate:
            return "Consecutive tool failures (%d)." % s.consecutive_tool_errors
    else:
        s.consecutive_tool_errors = s.same_error_count = 0
        s.last_error_sig = ""
    if s.exec_steps >= (s.review_after or cfg.review_checkpoint_steps):
        return "Scheduled review after %d executor invocations." % s.exec_steps
    return ""


def _report(args: dict, *, required: bool = False) -> str:
    fields = ("reason", "summary", "verified", "remaining")
    values = {
        name: args[name].strip() for name in fields if isinstance(args.get(name), str) and args[name].strip()
    }
    if "reason" not in values or (required and len(values) < len(fields)):
        return ""
    return json.dumps(values, ensure_ascii=False)


@dataclass
class Invocation:
    content: str = ""
    calls: List[dict] = field(default_factory=list)
    states: dict = field(default_factory=dict)
    finish: str = "stop"
    opaque: Optional[str] = field(default=None, repr=False)
    delayed: bool = False


class OrchestratorEngine:
    def __init__(
        self,
        config: OrchestratorConfig,
        store: Optional[SessionStore] = None,
        gateway_tools: Iterable[GatewayTool] = (),
    ) -> None:
        self.gateway = GatewayTools(gateway_tools)
        self.config = config
        self.store = (
            store
            if store is not None
            else SessionStore(
                ttl_sec=config.session_ttl_sec, max_sessions=config.max_sessions, db_path=config.session_db
            )
        )
        self.replay = ReplayCache(config.replay_bytes, config.session_ttl_sec)
        self.evidence = EvidenceCache()

    def _begin(
        self,
        model: str,
        messages: List[dict],
        metadata: Optional[dict],
        headers: Optional[dict],
        user: Optional[str],
        extra: dict,
        can_execute: bool,
        server_tools: bool = False,
    ) -> OrchestratorSession:
        planner, executor = parse_model_pair(model, presets=self.config.presets)
        sid = derive_session_id(messages, model, metadata, headers, user, extra)
        new_user = has_new_user_turn(messages)
        feedback = _feedback(messages)
        ids = _previous_ids(messages) if new_user else [str(m.get("tool_call_id") or "") for m in feedback]
        if "" in ids:
            raise SessionConflict("缺少工具调用 ID，无法核对结果。")
        choice = approval.decision(messages)
        s = self.store.checkout(
            sid,
            planner,
            executor,
            caller_scope(model, metadata, headers, user),
            ids,
            new_user,
            choice.reference,
        )
        if (
            s.server_tools != server_tools
            and not choice.cancel
            and not s.text_only
            and (not new_user or s.state in ("EXECUTE", "REVIEW_DUE", "AWAITING_APPROVAL"))
        ):
            raise SessionConflict("工具执行环境与原任务不同，未切换执行权限。")
        if not new_user and ids and ids == s.retry_ids:
            return s
        s.retry_ids = [] if new_user else ids
        if new_user:
            if s.state == "AWAITING_APPROVAL":
                if choice.cancel:
                    self.replay.discard(s.task_id)
                if approval.apply_decision(s, choice, can_execute):
                    s.turn_handoffs = 0
                    self.store.touch(s)
                    return s
                s.turn_handoffs = 0
            elif s.state in ("EXECUTE", "REVIEW_DUE"):
                s.review_reason = "User interrupted execution. Do not act on the new instruction."
                s.state, s.turn_handoffs = "REVIEW_DUE", 0
            elif s.state == "PAUSED" or (s.state == "PLAN" and (s.review_reason or s.pending)):
                s.state, s.turn_handoffs = "PLAN", 0
                s.review_reason = (
                    "New message while gathering evidence. Recheck current state before continuing."
                )
            else:
                if s.owner:
                    self.replay.discard(s.task_id)
                    s.reset_for_new_user_turn()
                s.text_only = not can_execute
                s.server_tools = server_tools
            s.approval_required = s.approval_required or self.config.require_approval or choice.requested
            s.awaiting_plan_text = s.awaiting_plan_text or choice.requested
            s.cancellation = choice.cancel
            s.extendible = False
        elif s.state == "EXECUTE":
            if not feedback and s.pending:
                raise SessionConflict("尚未收到对应的工具结果。")
            s.review_reason = _review_trigger(s, feedback, self.config)
            if s.review_reason:
                s.state = "REVIEW_DUE"
        elif s.state == "PLAN" and s.extendible and detect_tool_result_errors(feedback)[0]:
            s.extendible = False
        elif s.state == "AWAITING_APPROVAL":
            raise SessionConflict("等待用户确认当前计划，未执行。")
        s.pending.clear()
        return s

    def _request(
        self, s: OrchestratorSession, role: str, tools: List[dict], params: dict
    ) -> Tuple[str, dict, dict, dict]:
        planning = role == "PLAN"
        target = s.planner_model if planning else s.executor_model
        sticky = "orch_%s_%s" % (s.session_id, "plan" if planning else "exec")
        # Incoming gateway credentials must not be forwarded to either model server.
        h = {"X-Litellm-Session-Id": sticky}
        extra = copy.deepcopy(params.get("extra_body") or {})
        extra.update(
            copy.deepcopy(self.config.planner_extra_body if planning else self.config.executor_extra_body)
        )
        reserved = {
            "model",
            "messages",
            "input",
            "tools",
            "functions",
            "function_call",
            "tool_choice",
            "parallel_tool_calls",
            "stream",
            "session_id",
            "conversation_id",
            "user",
            "metadata",
            "authorization",
            "api_key",
            "x-api-key",
            "x-litellm-api-key",
            "api_base",
            "base_url",
            "headers",
            "extra_headers",
            "proxy_server_request",
            "litellm_params",
        }
        extra = {k: v for k, v in extra.items() if str(k).lower() not in reserved}
        options = {k: copy.deepcopy(v) for k, v in params.items() if k != "extra_body"}
        if role == "REVIEW_DUE":
            options.pop("response_format", None)
            options["tool_choice"] = "required"
            options.pop("parallel_tool_calls", None)
        else:
            choice = options.get("tool_choice")
            if choice == "none" and tools:
                # The client forbids external tools. Private handoffs stay server-side.
                options.pop("tool_choice", None)
            if isinstance(choice, dict) and (
                extract_tool_name(choice) in (VIRTUAL_TOOL_NAMES | {RECALL})
                or extract_tool_name(choice) not in {extract_tool_name(t) for t in tools}
            ):
                options.pop("tool_choice", None)
        return target, h, extra, options

    async def run_completion(
        self,
        model: str,
        messages: List[dict],
        tools: Optional[List[dict]],
        metadata: Optional[dict],
        headers: Optional[dict],
        user: Optional[str],
        passthrough_params: dict,
        backend_call: BackendCaller,
    ) -> dict:
        async for event in self._run(
            model, messages, tools, metadata, headers, user, passthrough_params, backend_call, False
        ):
            if "result" in event:
                return event["result"]
        raise RuntimeError("Missing orchestration result")

    async def run_streaming(
        self,
        model: str,
        messages: List[dict],
        tools: Optional[List[dict]],
        metadata: Optional[dict],
        headers: Optional[dict],
        user: Optional[str],
        passthrough_params: dict,
        backend_call: BackendCaller,
    ) -> AsyncIterator[dict]:
        async for event in self._run(
            model, messages, tools, metadata, headers, user, passthrough_params, backend_call, True
        ):
            if "result" in event:
                yield _chunk(final=event["result"])
            else:
                yield event

    def _offer(
        self, s: OrchestratorSession, role: str, direct: bool, client_tools: list, context: ToolHistory
    ) -> list:
        if role == "PLAN" and s.cancellation:
            return []
        if not client_tools and not s.text_only and not s.server_tools and role == "PLAN":
            return []
        if s.server_tools:
            # A server tool needs an explicit declaration. Client name heuristics do not apply.
            offered = self.gateway.available(role, direct)
            offered.extend(build_tools_for_role([], role, self.config, direct=direct))
        else:
            offered = build_tools_for_role(client_tools, role, self.config, direct=direct)
        if role == "PLAN" and not direct and not s.extendible:
            for tool in offered:
                if extract_tool_name(tool) == VIRTUAL_EXIT_PLAN:
                    tool["function"]["parameters"]["properties"].pop("continue_plan", None)
        if not direct and role != "REVIEW_DUE" and context.clipped and context.restored < 2:
            offered.append(copy.deepcopy(RECALL_SCHEMA))
        return offered

    async def _read(self, turn: Invocation, response: Any, stream: bool, usage: dict) -> AsyncIterator[dict]:
        if not stream:
            turn.content, turn.calls, turn.finish, counts = _extract_choice_message(response)
            turn.opaque = reasoning_field(response, False)
        else:
            pieces, opaque = [], []
            counts = None
            async for chunk in response:
                text, deltas, end, stats = _extract_stream_delta(chunk)
                if text:
                    pieces.append(text)
                    if not turn.delayed:
                        yield _chunk(text)
                value = reasoning_field(chunk, True)
                if value:
                    opaque.append(value)
                _merge_tool_deltas(turn.states, deltas)
                turn.finish = end or turn.finish
                counts = stats or counts
            turn.content = "".join(pieces)
            turn.opaque = "".join(opaque) or None
            turn.calls = _assemble(turn.states)
        _merge_usage(usage, counts)

    def _review(self, s: OrchestratorSession, args: dict, forced: bool) -> None:
        report = _report(args, required=forced)
        verified = str(args.get("verified", "")).lower()
        s.extendible = bool(
            forced
            and report
            and s.clean_segment
            and s.review_reason.startswith("Scheduled review")
            and not any(
                x in verified
                for x in (
                    "fail",
                    "error",
                    "not run",
                    "unknown",
                    "pending",
                    "none",
                    "skipped",
                    "失败",
                    "错误",
                    "未通过",
                    "未验证",
                    "未执行",
                    "未运行",
                    "未检查",
                    "不确定",
                )
            )
        )
        if not forced:
            s.review_reason = "Executor requested a decision."
        s.report = report or "No valid report received. Inspect tool evidence before continuing."
        s.state = "PLAN"

    def _next_plan(self, s: OrchestratorSession, args: dict, turn: Invocation) -> str:
        plan = args.get("plan")
        if not isinstance(plan, str) or not plan.strip():
            raise SessionConflict("规划模型未提交有效计划，未进入执行阶段。")
        conditions = str(args.get("stop_conditions") or "").strip()
        interval = self.config.review_checkpoint_steps
        if s.extendible and args.get("continue_plan") is True:
            interval = max(interval, min(self.config.max_review_steps, 2 * (s.review_after or interval)))
        s.review_after = interval
        if s.approval_required:
            turn.content = approval.stage(s, plan.strip(), conditions)
            turn.calls, turn.finish = [], "stop"
            return "return"
        s.start_execution(plan.strip(), conditions)
        return "switch"

    def _dispatch(
        self,
        s: OrchestratorSession,
        turn: Invocation,
        offered: list,
        direct: bool,
        history: ToolHistory,
        target: str,
    ) -> str:
        """Interpret a complete model turn. No real tool fragments leave before this gate."""
        role = s.state
        controls = VIRTUAL_TOOL_NAMES | {RECALL}
        virtual = [c for c in turn.calls if _tc_name(c) in controls]
        real = [c for c in turn.calls if _tc_name(c) not in controls]
        control = _tc_name(virtual[0]) if len(virtual) == 1 else ""
        args = _tc_args(virtual[0]) if control else {}
        names = {extract_tool_name(t) for t in offered}
        entering = control in (VIRTUAL_ENTER_PLAN, LEGACY_ESCALATE)
        truncated = turn.finish in ("length", "content_filter")
        if role == "REVIEW_DUE":
            self._review(s, args if entering and not real and not truncated else {}, forced=True)
            return "switch"
        if s.cancellation:
            if turn.calls or not turn.content.strip():
                turn.content = "已停止下发新操作，已交给客户端的操作请以客户端状态为准。"
            turn.calls, turn.finish = [], "stop"
            s.reset_for_new_user_turn()
            return "return"
        if turn.calls and truncated:
            raise SessionConflict("工具调用被截断，未执行。")
        if control == RECALL and not real and RECALL in names:
            if history.restore(args.get("tool_call_id")):
                return "restore"
            raise SessionConflict("无法定位需要恢复的工具结果，未重复执行原操作。")
        if role == "EXECUTE" and entering and not real and not direct:
            self._review(s, args, forced=False)
            return "switch"
        if virtual and (direct or role != "PLAN" or control != VIRTUAL_EXIT_PLAN or control not in names):
            raise SessionConflict("交接方向错误或同一回复包含冲突操作，未执行。")
        if real:
            # A mixed PLAN response may ask for more evidence. Only the reads survive.
            if not _valid_calls(real, names - controls):
                raise SessionConflict("工具不在当前阶段的允许范围内，或调用参数不完整，未执行。")
            historical = {
                c.get("id")
                for m in history.messages
                if m.get("role") == "assistant"
                for c in m.get("tool_calls") or []
            }
            if s.session_id.startswith("tmp_") or any(c["id"] in historical for c in real):
                _issue_call_ids(real, turn.states)
            s.pending = {c["id"]: verification_key(c) for c in real}
            self.replay.remember(s, target, role, real, turn.opaque)
            turn.calls, turn.finish = real, "tool_calls"
        elif control == VIRTUAL_EXIT_PLAN:
            return self._next_plan(s, args, turn)
        elif turn.finish == "tool_calls" or (not turn.content.strip() and turn.finish == "stop"):
            raise SessionConflict("模型没有返回可用的回复或工具调用。")
        elif turn.finish == "stop":
            if role == "PLAN" and s.awaiting_plan_text:
                turn.content = approval.stage(s, turn.content, "")
            else:
                s.reset_for_new_user_turn()
        return "return"

    async def _execute_tools(
        self, s: OrchestratorSession, turn: Invocation, history: ToolHistory, direct: bool, parallel: bool
    ) -> None:
        results = []
        cap = self.config.gateway_parallel_reads if parallel else 1
        for batch in self.gateway.batches(turn.calls, cap):
            if s.owner:
                await self.store.run(self.store.check_owner, s)
            results.extend(await self.gateway.run_batch(s, batch, direct, self.config.gateway_timeout_sec))
        history.append(
            {"role": "assistant", "content": turn.content or None, "tool_calls": turn.calls}, results
        )
        if s.state == "EXECUTE":
            s.review_reason = _review_trigger(s, results, self.config)
            if s.review_reason:
                s.state = "REVIEW_DUE"
        elif s.extendible and detect_tool_result_errors(results)[0]:
            s.extendible = False
        s.pending.clear()

    async def _run(
        self,
        model: str,
        messages: List[dict],
        tools: Optional[List[dict]],
        metadata: Optional[dict],
        headers: Optional[dict],
        user: Optional[str],
        params: dict,
        backend_call: BackendCaller,
        stream: bool,
    ) -> AsyncIterator[dict]:
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        target = ""
        cfg = self.config
        controls = VIRTUAL_TOOL_NAMES | {RECALL}
        client_tools = [t for t in tools or [] if extract_tool_name(t) not in controls]
        choice = params.get("tool_choice")
        if cfg.gateway_only or choice == "none":
            client_tools = []
        server_tools = bool(self.gateway and (cfg.gateway_only or not tools) and choice in (None, "auto"))
        try:
            if cfg.gateway_only and choice not in (None, "auto", "none"):
                raise SessionConflict("该入口只使用网关工具，未执行客户端指定的工具。")
            s = await self.store.run(
                self._begin,
                model,
                messages,
                metadata,
                headers,
                user,
                params.get("extra_body") or {},
                bool(client_tools) or server_tools,
                server_tools,
            )
            if s.text_only:
                client_tools = []
                s.server_tools = False
            same_model = (
                s.planner_model == s.executor_model and cfg.planner_extra_body == cfg.executor_extra_body
            )
            direct = same_model and not s.approval_required and not s.cancellation
            has_tools = bool(client_tools) or s.server_tools
            history = ToolHistory(messages, cfg, enabled=has_tools and not direct, evidence=self.evidence)
            task_id = s.task_id
            handoffs = gateway_calls = 0
            while True:
                if not has_tools and not s.text_only and s.state == "EXECUTE":
                    s.state = "REVIEW_DUE"
                    s.review_reason = "Client tools unavailable. Report current progress only."
                role = s.state
                if role == "PAUSED":
                    raise SessionConflict("任务已暂停，请发送新指令重新核对进度。")
                if s.cancellation and role == "PLAN" and not s.review_reason:
                    turn = Invocation(content="已取消，未下发新的执行操作。", delayed=True)
                    s.reset_for_new_user_turn()
                    await self.store.run(self.store.touch, s)
                    break

                offered = self._offer(s, role, direct, client_tools, history)
                target, h, extra, options = self._request(s, role, offered, params)
                prepared = prepare_messages_for_role(
                    history.messages, role, target, s, cfg, direct=direct, history_prepared=True
                )
                if offered:
                    prepared = model_view(prepared, s, target, role, cfg, self.replay)
                turn = Invocation(
                    delayed=s.server_tools
                    or role == "REVIEW_DUE"
                    or (role == "PLAN" and (s.approval_required or s.cancellation))
                )
                response = await backend_call(target, prepared, offered, stream, h, extra, options)
                async for part in self._read(turn, response, stream, usage):
                    yield part

                s.last_model_used = target
                if role == "EXECUTE":
                    s.exec_steps += 1
                try:
                    action = self._dispatch(s, turn, offered, direct, history, target)
                    if action == "restore":
                        continue
                    if s.server_tools and action == "return" and turn.calls:
                        gateway_calls += len(turn.calls)
                        if gateway_calls > cfg.max_gateway_calls:
                            raise SessionConflict("达到本次请求的网关工具调用上限，未继续操作。")
                        await self._execute_tools(
                            s, turn, history, direct, params.get("parallel_tool_calls") is not False
                        )
                        continue
                    if action == "switch":
                        if handoffs >= cfg.max_internal_handoffs or s.turn_handoffs >= cfg.max_turn_handoffs:
                            raise SessionConflict("已达到交接次数上限，保留当前计划和进度，请确认下一步。")
                        handoffs += 1
                        s.turn_handoffs += 1
                        await self.store.run(self.store.touch, s)
                        if stream and cfg.emit_handoff_banner:
                            next_model = s.executor_model if s.state == "EXECUTE" else s.planner_model
                            yield _chunk(f"\n> [Orchestrator] handing off to `{next_model}`\n\n")
                        continue
                except SessionConflict as error:
                    s.state = "PAUSED"
                    s.pending.clear()
                    s.review_reason = str(error)
                    turn = Invocation(content="编排已暂停。" + str(error), delayed=True)
                s.retry_ids.clear()
                await self.store.run(self.store.touch, s)
                break
            if s.task_id != task_id:
                self.replay.discard(task_id)
            state = s.state
        except SessionConflict as error:
            state = "PAUSED"
            turn = Invocation(content="编排已暂停。" + str(error), delayed=True)

        if stream:
            if turn.delayed and turn.content:
                yield _chunk(turn.content)
            for tool in _tool_chunks(turn.calls, turn.states):
                yield _chunk(tool=tool)
        yield {
            "result": {
                "model": model,
                "content": turn.content,
                "tool_calls": turn.calls,
                "finish_reason": turn.finish,
                "usage": usage,
                "state": state,
                "model_used": target,
            }
        }
