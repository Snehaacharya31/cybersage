"""Evaluate CyberSage for the project report.

1. Detector metrics come from train_detector.py (models/metrics.json).
2. RAG retrieval accuracy: does the correct ATT&CK technique appear in the top-1 / top-3 results?
3. LLM mapping accuracy WITH RAG vs WITHOUT RAG (needs Ollama running).

Usage:
    python evaluate.py
    python evaluate.py --k 3 --out results/evaluation.json
Extend data/labeled_alerts.json to ~50+ hand-labeled alerts for a stronger report.
"""
import argparse
import json

import config
import llm
from rag import Retriever


def evaluate(k=3):
    alerts = json.loads(config.LABELED_ALERTS_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()
    n = len(alerts)

    top1 = top3 = 0
    retrieved_all = []
    for a in alerts:
        res = retriever.retrieve(a["text"], k=k)
        ids = [r["id"] for r in res]
        retrieved_all.append(res)
        top1 += ids[0] == a["technique_id"]
        top3 += a["technique_id"] in ids[:3]

    results = {
        "n_alerts": n,
        "retrieval_backend": retriever.backend,
        "retrieval_top1_accuracy": top1 / n,
        "retrieval_top3_accuracy": top3 / n,
    }

    if llm.ollama_available():
        with_rag = without_rag = 0
        for a, ctx in zip(alerts, retrieved_all):
            r1 = llm.explain(a["text"], ctx, use_llm=True, use_rag=True)
            r2 = llm.explain(a["text"], ctx, use_llm=True, use_rag=False)
            with_rag += r1.get("technique_id") == a["technique_id"]
            without_rag += r2.get("technique_id") == a["technique_id"]
        results.update(
            {
                "llm_model": config.OLLAMA_MODEL,
                "llm_mapping_accuracy_with_rag": with_rag / n,
                "llm_mapping_accuracy_without_rag": without_rag / n,
            }
        )
    else:
        results["llm_note"] = "Ollama not running: LLM with/without RAG comparison skipped. Start Ollama and re-run."

    # Detector metrics (from training)
    if config.METRICS_PATH.exists():
        m = json.loads(config.METRICS_PATH.read_text())
        results["detector"] = {x: m[x] for x in ("model", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted")}
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "evaluation.json"))
    a = ap.parse_args()
    res = evaluate(a.k)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print(f"\nSaved to {a.out}")
