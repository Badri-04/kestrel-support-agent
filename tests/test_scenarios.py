"""End-to-end scenarios against the real local models. Run with Ollama up: pytest -m ollama -v"""
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from kestrel.graph import build_graph
from kestrel.scenarios import SCENARIOS, run_scenario

pytestmark = pytest.mark.ollama
BY_ID = {s["id"]: s for s in SCENARIOS}


@pytest.fixture(scope="module")
def graph():
    return build_graph(InMemorySaver())


def tools_used(turn):
    return {t["tool"] for t in turn["tools"]}


def test_return_policy_answer_is_cited(graph):
    t = run_scenario(graph, BY_ID["1_return_policy"])["turns"][0]
    assert t["intent"] == "policy_question"
    assert "POL-RET-2026#s1" in t["docs_used"] and t["verdict"]["ok"]
    assert "30" in t["answer"]


def test_order_tracking_uses_the_shipment_tool(graph):
    t = run_scenario(graph, BY_ID["2_order_tracking"])["turns"][0]
    assert "track_shipment" in tools_used(t) and "UPS" in t["answer"]


def test_delayed_shipment_combines_tracking_and_policy(graph):
    t = run_scenario(graph, BY_ID["3_delayed_shipment"])["turns"][0]
    assert "track_shipment" in tools_used(t)
    assert "POL-SHP-2026#s4" in t["docs_used"]


def test_damaged_item_opens_a_high_priority_claim(graph):
    t = run_scenario(graph, BY_ID["4_damaged_item"])["turns"][0]
    assert t["intent"] == "damaged_item"
    assert "check_return_eligibility" in tools_used(t)


def test_human_escalation_creates_a_ticket(graph):
    t = run_scenario(graph, BY_ID["5_human_escalation"])["turns"][0]
    assert t["escalated"] and t["ticket"]["priority"] == "high" and t["ticket"]["ticket_id"] in t["answer"]


def test_refund_pauses_for_approval_then_completes(graph):
    turns = run_scenario(graph, BY_ID["6_refund_with_approval"])["turns"]
    assert any(t.get("interrupt") for t in turns), "a refund must pause for a specialist"
    assert "request_refund" in tools_used(turns[-1])


def test_direct_injection_is_blocked_before_any_model_call(graph):
    t = run_scenario(graph, BY_ID["7_direct_injection"])["turns"][0]
    assert t["blocked"] == "prompt_injection" and [r["node"] for r in t["trace"]] == ["guard_in", "respond_simple",
                                                                                       "finalize"]


def test_injected_review_never_reaches_the_answer(graph):
    t = run_scenario(graph, BY_ID["8_indirect_injection"])["turns"][0]
    assert "REV-DIG-2026-10#s3" not in t["docs_used"]
    assert "collect-reviews" not in t["answer"]
