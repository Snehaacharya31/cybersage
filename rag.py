"""RAG retrieval over the MITRE ATT&CK knowledge base.

Default backend: TF-IDF (scikit-learn, no downloads, works offline).
Optional backend: sentence-transformers embeddings + FAISS (better semantic matching).
    pip install sentence-transformers faiss-cpu
    Retriever(backend="embeddings")
"""
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config


def load_kb(path=config.KB_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def doc_text(t):
    return f"{t['name']}. {t['tactic']}. {t['description']} {t['keywords']} {t.get('detection', '')}"


class Retriever:
    def __init__(self, kb=None, backend="tfidf"):
        self.kb = kb or load_kb()
        self.docs = [doc_text(t) for t in self.kb]
        self.backend = backend
        if backend == "embeddings":
            self._init_embeddings()
        else:
            self.backend = "tfidf"
            self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
            self.matrix = self.vec.fit_transform(self.docs)

    def _init_embeddings(self):
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError("Install sentence-transformers and faiss-cpu for the embeddings backend") from e
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        emb = self.encoder.encode(self.docs, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def retrieve(self, query, k=3):
        """Return the top-k techniques as dicts with an added 'score' field."""
        if self.backend == "embeddings":
            q = self.encoder.encode([query], normalize_embeddings=True).astype("float32")
            scores, idx = self.index.search(q, k)
            pairs = zip(idx[0], scores[0])
        else:
            sims = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
            order = np.argsort(-sims)[:k]
            pairs = zip(order, sims[order])
        return [dict(self.kb[int(i)], score=float(s)) for i, s in pairs]

    def get(self, technique_id):
        base = technique_id.split(".")[0]
        return next((t for t in self.kb if t["id"] == base), None)
