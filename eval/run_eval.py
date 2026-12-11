"""Offline evaluation on eval/golden.jsonl with the real local models.

Metrics: intent accuracy, retrieval recall@k (gold chunk among retrieved candidates),
trajectory metrics (tool precision/recall, groundedness, p95 latency),
and the regression gate against eval/baseline.json when it exists.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from langgraph.checkpoint.memory import InMemorySaver

from utils.trajectory_gate import Step, Trajectory, regression_gate, trajectory_metrics
from kestrel import __version__
from kestrel.config import SETTINGS
from kestrel.db import seed
from kestrel.graph import build_graph, turn_input

if __name__ == "__main__":
    cases = [json.loads(l) for l in (ROOT / "eval" / "golden.jsonl").read_text().splitlines() if l.strip()]
    seed(SETTINGS.db_path)
    graph = build_graph(InMemorySaver())
    rows, trajs, gold_tools = [], [], {}
    for c in cases:
        t0 = time.perf_counter()
        out = graph.invoke(turn_input(c["question"], c["customer"]), {"configurable": {"thread_id": f"eval-{c['id']}"},
                                                                       "recursion_limit": 40})
        dt = time.perf_counter() - t0
        retrieved = [d["chunk_id"] for d in out.get("candidates", [])]
        used = [d["chunk_id"] for d in out.get("docs", [])]
        steps = [Step(t["tool"], not (isinstance(t["result"], dict) and t["result"].get("error")),
                      (t["result"] or {}).get("error") if isinstance(t["result"], dict) else None)
                 for t in out.get("tool_results", [])]
        intent_ok = out.get("intent") == c["intent"]
        verified = bool((out.get("verdict") or {}).get("ok")) or out.get("verdict") is None
        trajs.append(Trajectory(c["id"], steps, success=intent_ok and set(c["tools"]) <= {s.tool for s in steps},
                                grounded=verified, tokens=0, latency_s=dt))
        gold_tools[c["id"]] = set(c["tools"])
        rows.append({"id": c["id"], "split": c.get("split", "dev"), "intent": out.get("intent"), "intent_ok": intent_ok,
                     "recall_at_k": (bool(set(c["gold_chunks"]) & set(retrieved + used)) if c["gold_chunks"] else None),
                     "tools": [s.tool for s in steps], "verified": verified, "seconds": round(dt, 2),
                     "question": c["question"], "answer": out.get("answer"), "contexts": [d["text"] for d in out.get("docs", [])],
                     "reference": c["reference"]})
        print(f"{c['id']}: intent={out.get('intent')} ok={intent_ok} tools={[s.tool for s in steps]} {dt:.1f}s", flush=True)
    m = trajectory_metrics(trajs, gold_tools)
    m.pop("tokens_per_task", None)
    rec = [r["recall_at_k"] for r in rows if r["recall_at_k"] is not None]
    for split in ("dev", "heldout"):          # held-out cases were written after the v2 rules, not used to tune them
        part = [r for r in rows if r["split"] == split]
        if part:
            m[f"intent_accuracy_{split}"] = sum(r["intent_ok"] for r in part) / len(part)
    m.update({"intent_accuracy": sum(r["intent_ok"] for r in rows) / len(rows),
              "retrieval_recall_at_k": sum(rec) / len(rec), "k": SETTINGS.top_k, "cases": len(rows), "version": __version__,
              "models": {"chat": SETTINGS.chat_model, "classifier": SETTINGS.classifier_model,
                         "grader": SETTINGS.grader_model, "tools": SETTINGS.tool_model}})
    res_dir = ROOT / "eval" / "results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    (res_dir / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(json.dumps(m, indent=2))
    base = ROOT / "eval" / "baseline.json"
    if base.exists():
        b = json.loads(base.read_text())
        b.setdefault("tokens_per_task", 0); m.setdefault("tokens_per_task", 0)
        ok, why = regression_gate(m, b)
        print("REGRESSION GATE:", "PASS" if ok else "FAIL", why)
        sys.exit(0 if ok else 1)
