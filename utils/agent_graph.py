"""a guarded retrieval agent in LangGraph.

Real APIs only: StateGraph, add_messages, interrupt/Command for human approval,
InMemorySaver checkpointing, BaseChatModel.bind_tools, AIMessage.tool_calls.
"""
from __future__ import annotations
import hashlib
import json
from operator import add
from typing import Annotated, Literal

from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

MAX_STEPS, MAX_TOKENS = 8, 40_000
TOOL_TIERS = {"search_docs": "read", "run_sql": "read",
              "create_ticket": "write_reversible", "issue_refund": "irreversible"}


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_groups: list[str]
    evidence: Annotated[list[dict], add]
    call_hashes: Annotated[list[str], add]
    pending: list[dict] # calls waiting for a human
    steps: int
    tokens_used: int
    stop_reason: str | None


def fingerprint(name: str, args: dict) -> str:
    return hashlib.sha1(f"{name}:{json.dumps(args, sort_keys=True)}".encode()).hexdigest()[:12]


def _reply(call: dict, payload) -> ToolMessage:
    return ToolMessage(content=json.dumps(payload)[:6000], tool_call_id=call["id"], name=call["name"])


def build_agent(model, tools: list[BaseTool], tiers: dict[str, str] | None = None,
                checkpointer="memory", max_steps: int = MAX_STEPS):
    """tiers: tool name -> read | write_reversible | irreversible.
    checkpointer=None compiles a subgraph that uses its parent's checkpointer."""
    tiers = TOOL_TIERS if tiers is None else tiers
    by_name = {t.name: t for t in tools}
    bound = model.bind_tools(tools)

    def agent(state: AgentState) -> dict:
        resp = bound.invoke(state["messages"])
        used = (resp.usage_metadata or {}).get("total_tokens", 0)
        return {"messages": [resp], "steps": state["steps"] + 1,
                "tokens_used": state["tokens_used"] + used}

    def run_tools(state: AgentState) -> dict:
        # A model can emit several tool calls in one turn; every call id needs a ToolMessage.
        seen = set(state["call_hashes"])
        msgs, evidence, hashes, pending = [], [], [], []
        cfg = {"configurable": {"user_groups": state["user_groups"]}}   # identity reaches the tool
        for call in state["messages"][-1].tool_calls:
            fp = fingerprint(call["name"], call["args"])
            tier = tiers.get(call["name"])
            if fp in seen:
                msgs.append(_reply(call, {"error": "DUPLICATE_CALL",
                                            "hint": "Change the query or answer with current evidence."}))
                continue
            if tier is None or call["name"] not in by_name:
                msgs.append(_reply(call, {"error": "UNKNOWN_TOOL"}))
                continue
            if tier == "irreversible":
                pending.append(call)          # answered later by the approval node
                continue
            try:
                result = by_name[call["name"]].invoke(call["args"], config=cfg)
            except TimeoutError:
                result = {"error": "TIMEOUT", "retryable": True}
            except (ValueError, TypeError) as e:
                result = {"error": "BAD_ARGUMENTS", "detail": str(e)[:300]}
            if isinstance(result, dict):
                evidence.extend(result.get("evidence", []))
            msgs.append(_reply(call, result))
            hashes.append(fp); seen.add(fp)
        return {"messages": msgs, "evidence": evidence, "call_hashes": hashes, "pending": pending}

    def approval(state: AgentState) -> dict:
        # interrupt() pauses the run and checkpoints it; resume with
        # graph.invoke(Command(resume={"<call id>": "approve" | "reject"}), config)
        decisions = interrupt({"approve_or_reject": [
            {"id": c["id"], "tool": c["name"], "args": c["args"]} for c in state["pending"]]})
        msgs = []
        cfg = {"configurable": {"user_groups": state["user_groups"]}}
        for call in state["pending"]:
            if decisions.get(call["id"]) == "approve":
                msgs.append(_reply(call, by_name[call["name"]].invoke(call["args"], config=cfg)))
            else:
                msgs.append(_reply(call, {"error": "REJECTED_BY_HUMAN"}))
        return {"messages": msgs, "pending": []}

    def finish(state: AgentState) -> dict:
        if state["stop_reason"]:
            return {}
        if state["steps"] >= max_steps:
            return {"stop_reason": "step_budget"}
        if state["tokens_used"] >= MAX_TOKENS:
            return {"stop_reason": "token_budget"}
        return {"stop_reason": "answered"}

    def after_agent(state: AgentState) -> Literal["tools", "finish"]:
        over = state["steps"] >= max_steps or state["tokens_used"] >= MAX_TOKENS
        return "tools" if state["messages"][-1].tool_calls and not over else "finish"

    def after_tools(state: AgentState) -> Literal["approval", "agent"]:
        return "approval" if state["pending"] else "agent"

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_node("approval", approval)
    g.add_node("finish", finish)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "finish"])
    g.add_conditional_edges("tools", after_tools, ["approval", "agent"])
    g.add_edge("approval", "agent")
    g.add_edge("finish", END)
    if checkpointer == "memory":
        checkpointer = InMemorySaver()                  # a checkpointer is required for interrupt()
    return g.compile(checkpointer=checkpointer)


def initial_state(question_messages: list, user_groups: list[str]) -> AgentState:
    return {"messages": question_messages, "user_groups": user_groups, "evidence": [],
            "call_hashes": [], "pending": [], "steps": 0, "tokens_used": 0, "stop_reason": None}
