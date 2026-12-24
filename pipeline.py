"""End-to-end pipeline: detect (ML) -> retrieve (RAG) -> explain (LLM)."""
import joblib
import numpy as np
import pandas as pd

import config
import llm
from rag import Retriever


def describe_flow(r):
    """Turn a flow record into a readable alert sentence (works with missing columns)."""
    g = lambda k, d=0: r.get(k, d) if r.get(k, d) == r.get(k, d) else d  # NaN-safe
    proto = config.PROTOCOLS.get(int(g("protocol_id", 0)), "TCP")
    src = g("src_ip", "unknown source")
    dst = g("dst_ip", "internal host")
    return (
        f"Source {src} to {dst} over {proto} port {int(g('dst_port'))}. "
        f"Duration {float(g('duration')):.1f}s, {float(g('packets_per_sec')):.0f} packets/sec, "
        f"{int(g('conn_count_60s'))} connections in 60s to {int(g('unique_dst_ports'))} distinct ports, "
        f"SYN ratio {float(g('syn_ratio')):.2f}, {int(g('failed_logins'))} failed logins, "
        f"HTTP error rate {float(g('http_error_rate')):.2f}, payload entropy {float(g('payload_entropy')):.1f}, "
        f"{int(g('src_bytes'))} bytes sent / {int(g('dst_bytes'))} bytes received."
    )


class CyberSage:
    def __init__(self, model_path=config.MODEL_PATH, retriever=None):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.le = bundle["label_encoder"]
        self.retriever = retriever or Retriever()

    def detect(self, df):
        """Add predicted_label, confidence and alert_text columns."""
        X = df.reindex(columns=self.features).replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median(numeric_only=True)).fillna(0)
        proba = self.model.predict_proba(X)
        out = df.copy()
        out["predicted_label"] = self.le.inverse_transform(proba.argmax(axis=1))
        out["confidence"] = proba.max(axis=1)
        out["alert_text"] = [describe_flow(r) for r in out.to_dict("records")]
        return out

    def query_for(self, row):
        hint = config.LABEL_HINTS.get(row.get("predicted_label"), "")
        return f"{row['alert_text']} {hint}"

    def explain_row(self, row, use_rag=True, use_llm=True, k=3):
        contexts = self.retriever.retrieve(self.query_for(row), k=k)
        result = llm.explain(
            row["alert_text"], contexts, label=row.get("predicted_label"),
            confidence=row.get("confidence"), use_llm=use_llm, use_rag=use_rag,
        )
        result["retrieved"] = [{"id": c["id"], "name": c["name"], "score": round(c["score"], 3)} for c in contexts]
        return result

    def attack_rows(self, detected):
        """Only the rows the detector flagged as attacks."""
        return detected[detected["predicted_label"] != "Normal"]
