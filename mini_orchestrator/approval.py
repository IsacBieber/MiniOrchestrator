"""Plan-only requests and version-bound decisions carried in ordinary chat messages."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import List

from mini_orchestrator.session_store import OrchestratorSession, SessionConflict

# These are conveniences for ordinary chat. Deployments needing a hard gate on
# every plan can select require_approval instead of relying on language matching.
_REQUEST = re.compile(
    r"(?:等|待|经|需要|先让|必须由)\s*(?:我|本人|用户|我方)(?:的)?\s*(?:明确|先)?\s*(?:确认|批准|同意|审核)"
    r"|(?:确认|批准|同意)(?:以)?后再(?:改|写|动|做|执行|操作|开始|实施)"
    r"|(?:只|仅|先)(?:要|需|给我|给出|给|看|列出|展示|提供|写|做|生成|看一下|说说|出|讨论|列个|给个|给我一个){0,3}"
    r"(?:一份|一下|一个|具体|你的|详细|实施|修改|实现|执行|开发|改动|设计){0,3}(?:计划|方案|规划)"
    r"|(?:先别|暂不|不要|不许|别|禁止)(?:直接|先|实际|立刻|马上)?(?:动手|修改代码|改代码|改文件|写入|执行|实施)"
    r"|\b(?:plan only|only (?:provide|show|give|write) (?:me )?(?:a |the )?plan|"
    r"(?:show|give|present|share) (?:me )?(?:a |the |your )?plan (?:first|before)|"
    r"(?:wait|ask|pause|stop) for (?:my |user )?(?:explicit )?(?:approval|confirmation)|"
    r"(?:do not|don't) (?:edit|implement|make changes|execute)(?: yet)?|"
    r"before (?:i |the user )?(?:approve|confirm))\b",
    re.I,
)
_APPROVE = re.compile(
    r"(?:批准(?:执行)?|确认(?:执行)?|同意(?:执行)?|可以(?:执行|开始)?|按计划执行|执行该计划|"
    r"approve(?:d)?|yes|go ahead|proceed|ok|okay)\s*(MO-[0-9a-f]{24})?[。.！! ]*",
    re.I,
)
_CANCEL = re.compile(
    r"(?:取消(?:计划|执行|任务)?|不要再执行|停下|停止(?:执行|任务)?|先停下|"
    r"cancel(?: (?:it|plan|task))?|stop(?: writing| now)?|abort)[。.！! ]*",
    re.I,
)
_MARKER = re.compile(r"\[MO-([0-9a-f]{24})\]")
_NEGATED = re.compile(
    r"(?:不用|无需|不必|不需要)(?:再|先)?(?:等|待)?我(?:确认|批准|同意)"
    r"|\b(?:don't|do not|no need to) wait for (?:my )?(?:approval|confirmation)\b",
    re.I,
)


def _text(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(c["text"]) for c in content if isinstance(c, dict) and isinstance(c.get("text"), str)
        ).strip()
    return ""


@dataclass(frozen=True)
class Decision:
    requested: bool = False
    approve: bool = False
    cancel: bool = False
    reference: str = ""


def decision(messages: List[dict], always: bool = False) -> Decision:
    if not messages or messages[-1].get("role") != "user":
        return Decision()
    text = _text(messages[-1])
    # Do not interpret a quoted command, tool result or partial "approve, but ..."
    # as consent. A plain yes binds only to the immediately preceding plan.
    match = _APPROVE.fullmatch(text)
    reference = ""
    if len(messages) > 1 and messages[-2].get("role") == "assistant":
        previous = _MARKER.findall(_text(messages[-2]))
        if previous:
            reference = "MO-" + previous[-1]
    explicit = match and match.group(1)
    if explicit:
        reference = "MO-" + explicit[3:].lower()
    if (
        not reference
        and match
        and re.match(r"批准|确认执行|同意执行|按计划执行|执行该计划|approve", text, re.I)
    ):
        raise SessionConflict("请保留上一条计划并回复「批准」，或附上当前计划编号。")
    return Decision(
        requested=always or bool(_REQUEST.search(_NEGATED.sub("", text))),
        approve=bool(match),
        cancel=bool(_CANCEL.fullmatch(text)),
        reference=reference,
    )


def stage(session: OrchestratorSession, plan: str, conditions: str) -> str:
    session.active_plan = plan
    session.stop_conditions = conditions
    session.plan_revision += 1
    session.state = "AWAITING_APPROVAL"
    session.report = session.review_reason = ""
    session.awaiting_plan_text = False
    session.approval_id = "MO-" + uuid.uuid4().hex[:24]
    scope = ("\n\n出现以下情况时重新规划\n" + conditions) if conditions else ""
    return (
        f"{plan}{scope}\n\n等待确认 · 第 {session.plan_revision} 版 [{session.approval_id}]\n"
        "尚未下发执行操作。回复「批准」执行本版，或直接提出修改要求。"
    )


def apply_decision(s: OrchestratorSession, choice: Decision, can_execute: bool) -> bool:
    """Return true only for a confirmed, still-current plan."""
    if s.state == "AWAITING_APPROVAL":
        if choice.cancel:
            s.reset_for_new_user_turn()
            s.cancellation = True
        elif choice.approve:
            if not choice.reference or choice.reference != s.approval_id:
                raise SessionConflict("请针对展示的计划确认，或回复「批准 MO-计划编号」。")
            if not can_execute and not s.text_only:
                raise SessionConflict("客户端未提供执行工具，未下发操作。")
            s.start_execution(s.active_plan, s.stop_conditions, approved=True)
            s.turn_handoffs = 0
            return True
        else:
            s.state = "PLAN"
            s.approval_id = ""
            s.awaiting_plan_text = True
            s.review_reason = "The user changed the pending plan. Revise it and await fresh approval."
    elif choice.reference and choice.approve:
        raise SessionConflict("这份计划已失效，请核对当前计划。")
    return False
