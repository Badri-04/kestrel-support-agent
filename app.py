"""Kestrel Outfitters support desk: Streamlit UI.

Run:  streamlit run app.py
"""
from __future__ import annotations
import base64
import json
import time
import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command

from kestrel import db
from kestrel.config import SETTINGS
from kestrel.graph import build_graph, open_checkpointer, turn_input
from kestrel.tools import (check_return_eligibility, create_support_ticket, get_order_details, list_my_orders,
                           track_shipment)

st.set_page_config(page_title="Kestrel Outfitters Support", page_icon="🏔️", layout="wide")
CUSTOMERS = {"C001": "Maya Chen", "C002": "Daniel Okafor", "C003": "Sofia Ramirez"}
NODE_LABEL = {"guard_in": "Input guard", "classify": "Intent", "vision": "Photo analysis", "tools": "Order tools",
              "rewrite": "Query rewrite", "retrieve": "Hybrid retrieval", "grade": "Relevance grading",
              "generate": "Answer", "verify": "Verification", "escalate": "Human handoff",
              "respond_simple": "Direct reply", "finalize": "Finalize",
              "approval": "Specialist approval"}


# -------------------- resources ------------------------------
@st.cache_resource(show_spinner="Loading the agent graph...")
def get_graph():
    return build_graph(open_checkpointer(SETTINGS.checkpoint_db))


@st.cache_data(ttl=30, show_spinner=False)
def model_status():
    try:
        from kestrel.models import ollama_status
        return ollama_status(), None
    except Exception as e:
        return {}, f"{type(e).__name__}: {e}"


def preflight() -> list[str]:
    problems = []
    if not SETTINGS.db_path.exists():
        problems.append("Database missing. Run: `python scripts/seed_db.py`")
    if not SETTINGS.chroma_dir.exists():
        problems.append("Vector index missing. Run: `python scripts/ingest.py`")
    return problems


def cfg_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40,
            "run_name": "kestrel-support-turn", "metadata": {"customer": st.session_state.customer}}


# ----------------------------------------------------------------------------- session
ss = st.session_state
ss.setdefault("customer", "C001")
ss.setdefault("threads", {})            # customer -> thread_id
ss.setdefault("turns", {})              # thread_id -> list of turn records (answer, docs, trace, ...)


def thread_id() -> str:
    if ss.customer not in ss.threads:
        ss.threads[ss.customer] = f"{ss.customer}-{uuid.uuid4().hex[:8]}"
    return ss.threads[ss.customer]


def tool_cfg() -> dict:
    return {"configurable": {"user_groups": [f"customer:{ss.customer}"], "thread_id": thread_id()}}


def pending_interrupt(tid: str):
    snap = get_graph().get_state(cfg_for(tid))
    for task in snap.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def record_turn(tid: str, question: str, values: dict, elapsed: float, image: bytes | None, status: str):
    ss.turns.setdefault(tid, []).append({
        "turn_id": (values.get("trace") or [{}])[0].get("turn_id", uuid.uuid4().hex[:8]),
        "question": question, "answer": values.get("answer"), "status": status, "image": image,
        "docs": values.get("docs", []), "candidates": values.get("candidates", []),
        "tool_results": values.get("tool_results", []), "trace": values.get("trace", []),
        "intent": values.get("intent"), "verdict": values.get("verdict"), "vision": values.get("vision"),
        "tool_path": values.get("tool_path"), "ticket": values.get("ticket"), "elapsed_s": round(elapsed, 2)})
    log_turn(tid, ss.turns[tid][-1])


def log_turn(tid: str, turn: dict) -> None:
    """Append every turn to traces/app_turns.jsonl: the raw material for audits and the chapter's traces."""
    rec = {k: v for k, v in turn.items() if k != "image"} | {"thread": tid, "customer": ss.customer,
                                                              "image_attached": bool(turn.get("image")),
                                                              "logged_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec["docs"] = [{k: d.get(k) for k in ("chunk_id", "title", "section", "page", "via")} for d in rec["docs"]]
    path = SETTINGS.db_path.parent.parent / "traces" / "app_turns.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


# ---------------------------- sidebar -----------------------------
with st.sidebar:
    st.markdown("### 🏔️ Kestrel Outfitters")
    st.caption("Fictional store · Case study")
    ss.customer = st.selectbox("Signed-in customer", list(CUSTOMERS), format_func=lambda c: f"{CUSTOMERS[c]} ({c})",
                               index=list(CUSTOMERS).index(ss.customer))
    if st.button("New conversation", width="stretch"):
        ss.threads.pop(ss.customer, None)
        st.rerun()
    st.caption(f"Thread: `{thread_id()}`")
    st.divider()
    st.markdown("**Local models (Ollama)**")
    status, err = model_status()
    if err:
        st.error(f"Ollama not reachable at {SETTINGS.ollama_base_url}. Start it with `ollama serve`.\n\n{err}")
    for role, info in status.items():
        st.markdown(f"{'🟢' if info['installed'] else '🔴'} {role}: `{info['model']}`")
    for p in preflight():
        st.warning(p)

tab_chat, tab_orders, tab_exec = st.tabs(["💬 Customer Chat", "📦 Order & Support", "🧭 Agent Execution"])


# ---------------------------- chat helpers -----------------------------
def render_citations(turn: dict):
    cited = set((turn.get("verdict") or {}).get("cited", []))
    docs = [d for d in turn["docs"] if d["chunk_id"] in cited] or turn["docs"]
    if not docs:
        return
    with st.expander(f"📄 Sources ({len(docs)})"):
        for d in docs:
            st.markdown(f"**[{d['chunk_id']}]** {d.get('title')} · {d.get('section')} · page {d.get('page')} "
                        f"· `{d.get('source_file')}`")
            st.caption(d["text"].split("\n", 1)[-1][:600])


def run_turn(tid: str, payload, question: str, image: bytes | None, resume: bool = False):
    """Stream one graph run: tokens from the answer node, node-by-node progress, then the final state."""
    graph, cfg = get_graph(), cfg_for(tid)
    t0 = time.perf_counter()
    with st.chat_message("assistant"):
        status = st.status("Working on it...", expanded=False)
        box, text = st.empty(), ""
        try:
            for mode, data in graph.stream(payload, cfg, stream_mode=["messages", "updates"], subgraphs=False):
                if mode == "messages":
                    chunk, meta = data
                    if meta.get("langgraph_node") == "generate" and getattr(chunk, "content", ""):
                        text += chunk.content
                        box.markdown(text + "▌")
                elif mode == "updates":
                    for node, upd in data.items():
                        if node == "__interrupt__":
                            status.update(label="Waiting for specialist approval", state="running")
                            continue
                        rec = (upd or {}).get("trace", [{}])[-1] if isinstance(upd, dict) else {}
                        info = {k: v for k, v in rec.items() if k in ("intent", "decision", "query", "path", "ok",
                                                                        "kept", "ticket")}
                        status.write(f"**{NODE_LABEL.get(node, node)}** · {rec.get('ms', '?')} ms "
                                     f"{json.dumps(info, default=str) if info else ''}")
                        if node == "verify" and not upd.get("verdict", {}).get("ok", True):
                            box.markdown(text + "\n\n_Checking that draft again..._")
                            text = ""
        except Exception as e:
            status.update(label="Error", state="error")
            box.error(f"The agent failed: {type(e).__name__}: {e}. Is Ollama running and the index built?")
            return
        values = graph.get_state(cfg).values
        intr = pending_interrupt(tid)
        if intr:
            calls = intr["approve_or_reject"]
            aid = f"{tid}:{calls[0]['id']}"
            db.record_approval(SETTINGS.db_path, aid, tid, ss.customer, intr)
            msg = ("I have prepared your refund request. Every refund is reviewed by a Customer Care specialist "
                   "before payment, so it is now waiting for their approval. You will see the result here.")
            box.info(msg)
            status.update(label="Paused for human approval", state="complete")
            record_turn(tid, question, values | {"answer": msg}, time.perf_counter() - t0, image, "pending_approval")
        else:
            box.markdown(values.get("answer") or "")
            status.update(label=f"Done in {time.perf_counter() - t0:.1f} s", state="complete")
            record_turn(tid, question, values, time.perf_counter() - t0, image, "resumed" if resume else "done")


# ---------------------- tab 1: chat -----------------------
with tab_chat:
    tid = thread_id()
    st.markdown(f"#### Hi {CUSTOMERS[ss.customer].split()[0]}, how can we help?")
    st.caption("Try: *How long do I have to return a jacket?* · *Where is my order KO-10502?* · "
               "*My stove from KO-10476 arrived damaged* (attach a photo) · *I want to talk to a person*")
    for i, t in enumerate(ss.turns.get(tid, [])):
        if t["question"]:
            with st.chat_message("user"):
                st.markdown(t["question"])
                if t.get("image"):
                    st.image(t["image"], width=220)
        with st.chat_message("assistant"):
            if t["status"] == "pending_approval":
                st.info(t["answer"])
            else:
                st.markdown(t["answer"] or "")
            render_citations(t)
            if t.get("ticket"):
                st.caption(f"🎫 Ticket {t['ticket']['ticket_id']} · priority {t['ticket']['priority']}")
            fb = st.feedback("thumbs", key=f"fb-{tid}-{i}")
            if fb is not None and not t.get("feedback_saved"):
                with db.session(SETTINGS.db_path) as c:
                    c.execute("INSERT INTO feedback (thread_id, turn_id, score, comment, created_at) "
                              "VALUES (?,?,?,?,date('now'))", (tid, t["turn_id"], int(fb), None))
                t["feedback_saved"] = True
    waiting = pending_interrupt(tid)
    if waiting:
        st.warning("A specialist is reviewing a refund in this conversation. Approve or reject it in "
                   "**Order & Support → Specialist approvals**, or start a new conversation.")
    prompt = st.chat_input("Ask about orders, returns, shipping, or products. You can attach a photo.",
                           accept_file=True, file_type=["jpg", "jpeg", "png"], disabled=bool(waiting))
    if prompt:
        q = (prompt.text or "").strip() or "I attached a photo of my item."
        img = prompt.files[0].getvalue() if prompt.files else None
        with st.chat_message("user"):
            st.markdown(q)
            if img:
                st.image(img, width=220)
        run_turn(tid, turn_input(q, ss.customer, base64.b64encode(img).decode() if img else None), q, img)
        st.rerun()


# ------------------------- tab 2: orders & support ----------------------
with tab_orders:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Orders")
        orders = list_my_orders.invoke({}, config=tool_cfg())["orders"]
        st.dataframe(pd.DataFrame([{**o, "items": ", ".join(o["items"])} for o in orders]), hide_index=True,
                     width="stretch")
        oid = st.selectbox("Order", [o["order_id"] for o in orders])
        if oid:
            det = get_order_details.invoke({"order_id": oid}, config=tool_cfg())
            trk = track_shipment.invoke({"order_id": oid}, config=tool_cfg())
            c1, c2, c3 = st.columns(3)
            c1.metric("Status", det["order"]["status"].replace("_", " "))
            c2.metric("Promised", trk.get("promised_on") or "not shipped")
            c3.metric("Business days late", trk.get("business_days_late", 0))
            if trk.get("events"):
                st.markdown("**Shipping timeline**")
                for ev in reversed(trk["events"]):
                    st.markdown(f"- `{ev['at']}` · {ev['location']} · {ev['event']}")
            st.markdown("**Return eligibility**")
            reason = st.radio("Reason", ["standard", "damaged"], horizontal=True, key=f"reason-{oid}")
            elig = check_return_eligibility.invoke({"order_id": oid, "reason": reason}, config=tool_cfg())
            if "items" in elig:
                st.dataframe(pd.DataFrame(elig["items"]).drop(columns=["policy"], errors="ignore"), hide_index=True,
                             width="stretch")
            else:
                st.info(f"{elig['code']}: {elig['detail']}")
    with right:
        st.markdown("#### Support tickets")
        with db.session(SETTINGS.db_path) as c:
            tickets = [dict(r) for r in c.execute("SELECT ticket_id, order_id, category, priority, status, summary, "
                                                   "created_at FROM tickets WHERE customer_id=? ORDER BY ticket_id "
                                                   "DESC", (ss.customer,))]
        st.dataframe(pd.DataFrame(tickets) if tickets else pd.DataFrame(columns=["ticket_id"]), hide_index=True,
                     width="stretch")
        with st.form("new_ticket", clear_on_submit=True):
            st.markdown("**Open a ticket**")
            cat = st.selectbox("Category", ["return", "refund", "carrier_trace", "damage_claim", "warranty", "other"])
            t_order = st.selectbox("Order (optional)", ["none"] + [o["order_id"] for o in orders])
            summ = st.text_area("Summary", max_chars=500)
            prio = st.radio("Priority", ["normal", "high"], horizontal=True)
            if st.form_submit_button("Create ticket") and summ.strip():
                t = create_support_ticket.invoke({"category": cat, "summary": summ, "priority": prio,
                                                  "order_id": None if t_order == "none" else t_order},
                                                 config=tool_cfg())
                st.success(f"Created {t['ticket_id']}")
        st.divider()
        st.markdown("#### Specialist approvals")
        st.caption("Human-in-the-loop: the graph is paused on `interrupt()` until a specialist decides.")
        with db.session(SETTINGS.db_path) as c:
            pend = [dict(r) for r in c.execute("SELECT * FROM approvals WHERE status='pending' ORDER BY created_at")]
        if not pend:
            st.caption("No pending approvals.")
        for a in pend:
            payload = json.loads(a["payload"])
            with st.container(border=True):
                st.markdown(f"**{a['approval_id']}** · customer {a['customer_id']}")
                for call in payload["approve_or_reject"]:
                    st.code(f"{call['tool']}({json.dumps(call['args'])})", language="python")
                b1, b2 = st.columns(2)
                decision = "approve" if b1.button("Approve", key=f"ap-{a['approval_id']}", type="primary") else \
                           "reject" if b2.button("Reject", key=f"rj-{a['approval_id']}") else None
                if decision:
                    db.decide_approval(SETTINGS.db_path, a["approval_id"],
                                       "approved" if decision == "approve" else "rejected", "specialist-demo")
                    decisions = {call["id"]: decision for call in payload["approve_or_reject"]}
                    prev = ss.customer
                    ss.customer = a["customer_id"]
                    run_turn(a["thread_id"], Command(resume=decisions), "", None, resume=True)
                    ss.customer = prev
                    st.rerun()


# ---------------------- tab 3: agent execution -----------------------
def graph_dot(visited: list[str]) -> str:
    g = get_graph().get_graph()
    seen = set(visited)
    lines = ['digraph G { rankdir=LR; bgcolor="white"; node [shape=box, style="rounded,filled", fontname="Helvetica",'
             ' fontsize=10, color="#d0d5dd", fillcolor="#ffffff"]; edge [color="#98a2b3", arrowsize=0.6];']
    for n in g.nodes:
        if n in ("__start__", "__end__"):
            lines.append(f'"{n}" [label="{n.strip("_")}", shape=circle, fillcolor="#f2f4f7", fontsize=8];')
        else:
            fill = "#e8f3ec" if n in seen else "#ffffff"
            col = "#1f7a4d" if n in seen else "#d0d5dd"
            lines.append(f'"{n}" [label="{NODE_LABEL.get(n, n)}", fillcolor="{fill}", color="{col}"];')
    path = list(zip(visited, visited[1:]))
    for e in g.edges:
        hot = (e.source, e.target) in path
        style = ', color="#1f7a4d", penwidth=2' if hot else (', style=dashed' if e.conditional else '')
        lines.append(f'"{e.source}" -> "{e.target}" [{style.lstrip(", ")}];')
    lines.append("}")
    return "\n".join(lines)


with tab_exec:
    tid = thread_id()
    turns = ss.turns.get(tid, [])
    if not turns:
        st.info("Send a message in Customer Chat to see the graph run here.")
    else:
        idx = st.selectbox("Turn", list(range(len(turns)))[::-1],
                           format_func=lambda i: f"#{i + 1} · {turns[i]['question'][:70] or '(approval resume)'}")
        t = turns[idx]
        trace = [r for r in t["trace"] if r["node"] != "__turn__"]
        visited = ["__start__"] + [r["node"] for r in trace] + ["__end__"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Intent", t.get("intent") or "-")
        m2.metric("Graph time", f"{sum(r['ms'] for r in trace) / 1000:.1f} s")
        m3.metric("Tool path", t.get("tool_path") or "-")
        m4.metric("Verified", "yes" if (t.get("verdict") or {}).get("ok") else "no" if t.get("verdict") else "-")
        st.graphviz_chart(graph_dot(visited), width="stretch")
        st.markdown("**Node trace (routing decisions and timings)**")
        st.dataframe(pd.DataFrame([{"step": i + 1, "node": r["node"], "ms": r["ms"],
                                    "details": json.dumps({k: v for k, v in r.items() if k not in ("node", "ms")},
                                                          default=str)} for i, r in enumerate(trace)]),
                     hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Retrieved documents and relevance**")
            if t["candidates"]:
                st.dataframe(pd.DataFrame([{"chunk": d["chunk_id"], "rerank_score": d.get("rerank_score"),
                                            "relevant": d.get("relevant"), "grader": d.get("grade_reason")}
                                           for d in t["candidates"]]), hide_index=True, width="stretch")
            extra = [d["chunk_id"] for d in t["docs"] if d.get("via") == "tool_policy_ref"]
            if extra:
                st.caption(f"Added from tool results (policy sections the tool applied): {', '.join(extra)}")
        with c2:
            st.markdown("**Selected tools**")
            for tr in t["tool_results"]:
                with st.expander(f"{tr['tool']}({json.dumps(tr['args'])})"):
                    st.json(tr["result"])
            if t.get("vision"):
                st.markdown("**Photo analysis**")
                st.json(t["vision"])
        if t.get("verdict"):
            st.markdown("**Verification**")
            st.json({k: v for k, v in t["verdict"].items() if k != "safe_answer"})
