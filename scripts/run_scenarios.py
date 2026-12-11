"""Run the eight case-study scenarios against the local Ollama models and save real traces.

Output: traces/<scenario>.json (full trace) and traces/scenarios.md (readable summary).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from langgraph.checkpoint.memory import InMemorySaver
from kestrel.config import ROOT, SETTINGS
from kestrel.db import seed
from kestrel.graph import build_graph
from kestrel.scenarios import SCENARIOS, run_scenario, to_markdown

if __name__ == "__main__":
    only = set(sys.argv[1:])
    seed(SETTINGS.db_path)                                  # fresh, reproducible records
    graph = build_graph(InMemorySaver())
    out_dir = ROOT / "traces"
    out_dir.mkdir(exist_ok=True)
    md = ["# Scenario traces", f"Models: chat={SETTINGS.chat_model}, tools={SETTINGS.tool_model}, "
          f"classifier={SETTINGS.classifier_model}, grader={SETTINGS.grader_model}, embed={SETTINGS.embed_model}, "
          f"vision={SETTINGS.vision_model}, reranker={SETTINGS.reranker}", ""]
    for old in out_dir.glob("[0-9]_*.json"):          # a run replaces the previous scenario traces
        old.unlink()
    for sc in SCENARIOS:
        if only and sc["id"] not in only:
            continue
        print(f"running {sc['id']} ...", flush=True)
        res = run_scenario(graph, sc)
        (out_dir / f"{sc['id']}.json").write_text(json.dumps(res, indent=2, default=str))
        md.append(to_markdown(res))
        print(to_markdown(res), flush=True)
    (out_dir / "scenarios.md").write_text("\n".join(md))
