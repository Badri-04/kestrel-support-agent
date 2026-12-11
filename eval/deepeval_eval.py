"""DeepEval faithfulness and answer relevancy with a local Ollama judge.

Run eval/run_eval.py first. DeepEval may ask you to log in on first use; answer no to keep it local.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kestrel.config import SETTINGS

if __name__ == "__main__":
    from deepeval import evaluate
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.models import OllamaModel
    from deepeval.test_case import LLMTestCase
    
    judge = OllamaModel(model=sys.argv[1] if len(sys.argv) > 1 else SETTINGS.chat_model,
                        base_url=SETTINGS.ollama_base_url, temperature=0)
    runs = [json.loads(l) for l in (ROOT / "eval" / "results" / "runs.jsonl").read_text().splitlines()]
    cases = [LLMTestCase(input=r["question"], actual_output=r["answer"], retrieval_context=r["contexts"],
                         expected_output=r["reference"]) for r in runs if r["contexts"]]
    evaluate(cases, [FaithfulnessMetric(model=judge, threshold=0.7), AnswerRelevancyMetric(model=judge, threshold=0.7)])
