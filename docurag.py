"""DocuRAG - retrieval-augmented question answering over a folder of documents.

Pipeline: load .md/.txt/.py files -> split into overlapping chunks -> index with
BM25 (implemented here) and TF-IDF -> fuse rankings with Reciprocal Rank Fusion ->
answer with the best-supported sentences and cite the source chunks.

Generation: by default the answer is EXTRACTIVE (no model, fully offline, cannot invent
facts). If an OpenAI-compatible endpoint is configured (env LLM_API_URL, LLM_API_KEY,
LLM_MODEL), the retrieved chunks are sent as context and the model writes the answer,
still citing [n] sources.

Usage:
  python docurag.py ask "How does the indirect illumination model work?"
  python docurag.py eval      # Recall@k / MRR for BM25, TF-IDF and hybrid
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).parent
TOKEN = re.compile(r"[a-zA-Z0-9à-ÿ]+")
STOP = set("the a an of to and or in on for with is are be it this that as by at from we you i our your can".split())


def tokens(text: str) -> list[str]:
    return [t for t in (w.lower() for w in TOKEN.findall(text)) if t not in STOP]


def chunk(text: str, source: str, size: int = 90, overlap: int = 30) -> list[dict]:
    words, out = text.split(), []
    for start in range(0, max(1, len(words) - overlap), size - overlap):
        piece = " ".join(words[start:start + size])
        if piece.strip():
            out.append({"source": source, "start_word": start, "text": piece})
    return out


class BM25:
    """Okapi BM25 (Robertson & Zaragoza, 2009)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            s[i] = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return s


class DocuRAG:
    def __init__(self, folder: Path):
        self.chunks: list[dict] = []
        for f in sorted(folder.glob("*")):
            if f.suffix in {".md", ".txt", ".py"}:
                self.chunks += chunk(f.read_text(encoding="utf-8"), f.name)
        self.bm25 = BM25([tokens(c["text"]) for c in self.chunks])
        self.tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
        self.m = self.tfidf.fit_transform([c["text"] for c in self.chunks])

    def rank(self, q: str, method: str = "hybrid") -> list[int]:
        bm = np.argsort(-self.bm25.scores(tokens(q)))
        tf = np.argsort(-(self.m @ self.tfidf.transform([q]).T).toarray().ravel())
        if method == "bm25":
            return [int(i) for i in bm]
        if method == "tfidf":
            return [int(i) for i in tf]
        rrf: Counter = Counter()                     # Reciprocal Rank Fusion, k = 60
        for ranking in (bm, tf):
            for r, i in enumerate(ranking[:50]):
                rrf[int(i)] += 1 / (60 + r)
        return [i for i, _ in rrf.most_common()]

    def answer(self, q: str, k: int = 3) -> dict:
        top = [self.chunks[i] for i in self.rank(q)[:k]]
        if os.environ.get("LLM_API_URL"):
            return {"answer": self._llm(q, top), "sources": top}
        qt = set(tokens(q))
        sents = [(len(qt & set(tokens(s))), s.strip(), n) for n, c in enumerate(top, 1)
                 for s in re.split(r"(?<=[.!?])\s+", c["text"]) if len(s.split()) > 5]
        best = sorted(sents, key=lambda x: -x[0])[:2]
        text = " ".join(f"{s} [{n}]" for _, s, n in best) or "No supporting passage found."
        return {"answer": text, "sources": top}

    def _llm(self, q: str, top: list[dict]) -> str:
        ctx = "\n\n".join(f"[{n}] ({c['source']}) {c['text']}" for n, c in enumerate(top, 1))
        body = {"model": os.environ.get("LLM_MODEL", "gpt-4o-mini"), "temperature": 0, "messages": [
            {"role": "system", "content": "Answer only from the context. Cite sources as [n]. Say so if the answer is not in the context."},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}]}
        req = urllib.request.Request(os.environ["LLM_API_URL"], json.dumps(body).encode(),
                                     {"Content-Type": "application/json",
                                      "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}"})
        return json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"]["content"]


def evaluate(rag: DocuRAG) -> str:
    qs = json.loads((ROOT / "eval_questions.json").read_text(encoding="utf-8"))
    lines = ["| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |", "|---|---|---|---|---|"]
    for method in ("bm25", "tfidf", "hybrid"):
        hits = {1: 0, 3: 0, 5: 0}
        mrr = 0.0
        for item in qs:
            ranks = rag.rank(item["q"], method)
            pos = next((r for r, i in enumerate(ranks) if item["must_contain"].lower() in rag.chunks[i]["text"].lower()), None)
            if pos is not None:
                mrr += 1 / (pos + 1)
                for k in hits:
                    hits[k] += pos < k
        n = len(qs)
        lines.append(f"| {method} | {hits[1] / n:.0%} | {hits[3] / n:.0%} | {hits[5] / n:.0%} | {mrr / n:.2f} |")
    files = len({c["source"] for c in rag.chunks})
    return f"Corpus: {len(rag.chunks)} chunks from {files} files. Questions: {len(qs)} (a hit = a retrieved chunk containing the expected passage).\n\n" + "\n".join(lines)


if __name__ == "__main__":
    rag = DocuRAG(ROOT / "corpus")
    if len(sys.argv) > 2 and sys.argv[1] == "ask":
        r = rag.answer(" ".join(sys.argv[2:]))
        print(r["answer"])
        for n, c in enumerate(r["sources"], 1):
            print(f"  [{n}] {c['source']} (from word {c['start_word']})")
    else:
        rep = evaluate(rag)
        (ROOT / "RESULTS.md").write_text("# DocuRAG retrieval evaluation\n\n" + rep + "\n", encoding="utf-8")
        print(rep)
