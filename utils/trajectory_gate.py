"""trajectory metrics, judge calibration, and a regression gate."""
from __future__ import annotations
import json, statistics
from dataclasses import dataclass
from sklearn.metrics import cohen_kappa_score

@dataclass
class Step:
    tool: str
    args_valid: bool
    error: str | None

@dataclass
class Trajectory:
    case_id: str
    steps: list[Step]
    success: bool                 # judged against the gold outcome
    grounded: bool                # all claims supported
    tokens: int
    latency_s: float

def _p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[int(0.95 * (len(xs) - 1))] if xs else 0.0

def trajectory_metrics(trajs: list[Trajectory], gold_tools: dict[str, set[str]]) -> dict:
    """gold_tools[case_id] = tools a correct trajectory must use (any order)."""
    if not trajs:
        raise ValueError("empty evaluation set")
    tp = fp = fn = loops = redundant = 0
    for t in trajs:
        used = [s.tool for s in t.steps]
        exp, got = gold_tools.get(t.case_id, set()), set(used)
        tp += len(got & exp); fp += len(got - exp); fn += len(exp - got)
        redundant += len(used) - len(got)
        loops += int(any(used[i] == used[i + 1] == used[i + 2] for i in range(len(used) - 2)))
    steps = [s for t in trajs for s in t.steps]
    n = len(trajs)
    return {
        "task_success": sum(t.success for t in trajs) / n,
        "groundedness": sum(t.grounded for t in trajs) / n,
        "tool_precision": tp / (tp + fp) if tp + fp else 1.0,   # chosen tools that were needed
        "tool_recall": tp / (tp + fn) if tp + fn else 1.0,      # needed tools that were chosen
        "loop_rate": loops / n,
        "redundant_calls_per_task": redundant / n,
        "arg_validity": sum(s.args_valid for s in steps) / len(steps) if steps else 1.0,
        "p95_latency_s": _p95([t.latency_s for t in trajs]),
        "tokens_per_task": statistics.mean(t.tokens for t in trajs),
    }

def judge_is_calibrated(human: list[int], judge: list[int], min_kappa: float = 0.6) -> bool:
    """Refuse to use a judge whose agreement with humans is too low."""
    return cohen_kappa_score(human, judge) >= min_kappa

GATES = {                       # metric: (rule, tolerance)
    "task_success":    ("abs_drop", 0.02),    # may fall by at most 2 points
    "groundedness":    ("abs_drop", 0.01),
    "tool_precision":  ("abs_drop", 0.03),
    "loop_rate":       ("abs_rise", 0.01),
    "p95_latency_s":   ("rel_rise", 0.15),    # may grow by at most 15%
    "tokens_per_task": ("rel_rise", 0.10),
}

def regression_gate(candidate: dict, baseline: dict) -> tuple[bool, list[str]]:
    failures = []
    for m, (rule, tol) in GATES.items():
        c, b = candidate[m], baseline[m]
        if rule == "abs_drop":
            worse = c < b - tol
        elif rule == "abs_rise":
            worse = c > b + tol
        else:                                  # rel_rise
            worse = b > 0 and (c - b) / b > tol
        if worse:
            failures.append(f"{m}: baseline={b:.3f} candidate={c:.3f} rule={rule}({tol})")
    return (not failures), failures

if __name__ == "__main__":
    cand, base = json.load(open("candidate.json")), json.load(open("baseline.json"))
    ok, why = regression_gate(cand, base)
    print("PASS" if ok else "BLOCK\n" + "\n".join(why))
    raise SystemExit(0 if ok else 1)
