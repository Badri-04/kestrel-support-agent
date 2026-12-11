"""RAGAS scores for the policy answers in eval/results/runs.jsonl, judged by a local Ollama model.

Run eval/run_eval.py first. Local judges are weaker than large hosted models; treat
these scores as a trend across versions, not as absolute truth.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kestrel.config import SETTINGS

if __name__ == "__main__":
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy
    from ragas.run_config import RunConfig
    
    judge_model = sys.argv[1] if len(sys.argv) > 1 else SETTINGS.chat_model
    runs = [json.loads(l) for l in (ROOT / "eval" / "results" / "runs.jsonl").read_text().splitlines()]
    runs = [r for r in runs if r["contexts"]]                       # RAGAS needs retrieved contexts
    ds = EvaluationDataset.from_list([{"user_input": r["question"], "response": r["answer"],
                                       "retrieved_contexts": r["contexts"], "reference": r["reference"]} for r in runs])
    llm = LangchainLLMWrapper(ChatOllama(model=judge_model, base_url=SETTINGS.ollama_base_url, temperature=0,
                                             num_ctx=SETTINGS.num_ctx, format="json"))
    emb = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=SETTINGS.embed_model, base_url=SETTINGS.ollama_base_url))
    res = evaluate(ds, metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference()],
                       llm=llm, embeddings=emb, run_config=RunConfig(max_workers=2, timeout=300))
    df = res.to_pandas()
    out = ROOT / "eval" / "results" / "ragas.csv"
    df.to_csv(out, index=False)
    print(df[["user_input", "faithfulness", "answer_relevancy", "llm_context_precision_with_reference"]].to_string())
    print("\nmeans:", df[["faithfulness", "answer_relevancy", "llm_context_precision_with_reference"]].mean().round(3).to_dict())
    print(f"judge: {judge_model}; saved {out}")
