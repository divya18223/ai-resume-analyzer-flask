"""
retrieval.py - the RAG "retrieval" part. Works completely without Ollama.

Each knowledge record is turned into one text document. TF-IDF vectors are built for all
records; the user's question is converted the same way and compared with cosine similarity.
"""
import csv
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config

FIELDS = ["id", "topic", "question", "answer", "source_name", "source_url"]


def load_knowledge(path=None):
    with open(path or config.KNOWLEDGE_JSON, encoding="utf-8") as f:
        return json.load(f)


def export_csv(records, csv_path):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in FIELDS})


class KnowledgeBase:
    def __init__(self, records=None, path=None):
        self.records = records if records is not None else load_knowledge(path)
        docs = [f"{r['topic']} {r['question']} {r['answer']}" for r in self.records]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(docs) if docs else None

    def __len__(self):
        return len(self.records)

    def retrieve(self, query, top_k=None, min_score=None):
        """Return up to top_k records (best first) with a 'score' (cosine similarity 0-1)."""
        top_k = config.RAG_TOP_K if top_k is None else top_k
        min_score = config.RAG_MIN_SCORE if min_score is None else min_score
        if not query or not query.strip() or self.matrix is None:
            return []
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [dict(self.records[i], score=round(float(scores[i]), 3))
                for i in ranked if scores[i] >= min_score]
