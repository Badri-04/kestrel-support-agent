"""Corrective RAG (CRAG) in LangGraph.

Grade each retrieved chunk with a typed grader, rewrite the query when evidence
is weak, fall back to web search after the retry budget, and check that every
number in the answer appears in the evidence before returning it.
"""
from __future__ import annotations
import re
from decimal import Decimal, InvalidOperation
from typing import Callable, Literal

from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

MAX_REWRITES = 2


class Grade(BaseModel):
    relevant: bool
    reason: str = Field(max_length=200)


class Rewrite(BaseModel):
    query: str = Field(min_length=3, max_length=300)


class CragState(TypedDict):
    question: str     # original question, which is never rewritten
    query: str        # current query, which may be rewritten
    docs: list[dict]  # retrieved documents
    kept: list[dict]  # documents that passed grading
    rewrites: int
    used_web: bool
    answer: str | None
    status: str | None


def numbers_in(text: str) -> set[Decimal]:
    out = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        try:
            out.add(Decimal(raw.replace(",", "")).normalize())
        except InvalidOperation:
            pass
    return out


def build_crag(model, retrieve: Callable[[str], list[dict]], web_search: Callable[[str], list[dict]]):
    grader = model.with_structured_output(Grade)
    rewriter = model.with_structured_output(Rewrite)

    def do_retrieve(s: CragState) -> dict:
        return {"docs": retrieve(s["query"])}

    def grade(s: CragState) -> dict:
        kept = [d for d in s["docs"] if grader.invoke([
            SystemMessage("Is this passage useful for answering the question? Judge only the passage."),
            HumanMessage(f"Question: {s['question']}\nPassage: {d['text']}")]).relevant]
        return {"kept": kept}

    def rewrite(s: CragState) -> dict:
        r = rewriter.invoke([SystemMessage("Rewrite the search query to find better evidence. Keep all constraints."),
                             HumanMessage(f"Question: {s['question']}\nFailed query: {s['query']}")])
        return {"query": r.query, "rewrites": s["rewrites"] + 1}

    def web(s: CragState) -> dict:
        return {"kept": web_search(s["query"]), "used_web": True}

    def generate(s: CragState) -> dict:
        if not s["kept"]:
            return {"answer": "I could not find evidence for this.", "status": "abstained"}
        ctx = "\n".join(f"[{d['id']}] {d['text']}" for d in s["kept"])
        msg = model.invoke([SystemMessage("Answer only from the context. Cite ids in brackets."),
                            HumanMessage(f"Context:\n{ctx}\n\nQuestion: {s['question']}")])
        unsupported = numbers_in(msg.content) - numbers_in(ctx)
        if unsupported:                       # a number the evidence does not contain
            return {"answer": "I found evidence but could not verify the figures.",
                    "status": "unverified_numbers"}
        return {"answer": msg.content, "status": "web" if s["used_web"] else "grounded"}
        
    def route(s: CragState) -> Literal["generate", "rewrite", "web"]:
        if s["kept"]:
            return "generate"
        return "rewrite" if s["rewrites"] < MAX_REWRITES else "web"

    g = StateGraph(CragState)
    for n, f in [("retrieve", do_retrieve), ("grade", grade), ("rewrite", rewrite),
                    ("web", web), ("generate", generate)]:
        g.add_node(n, f)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, ["generate", "rewrite", "web"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("web", "generate")
    g.add_edge("generate", END)
    return g.compile()


def start(question: str) -> CragState:
    return {"question": question, "query": question, "docs": [], "kept": [], "rewrites": 0,
            "used_web": False, "answer": None, "status": None}
