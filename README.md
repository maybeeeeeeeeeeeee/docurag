# DocuRAG - question answering over your documents, with sources

Linked to my work on LLM and RAG systems at LiadTech. Point it at a folder; it chunks the files (90 words, 30 overlap), indexes them with **BM25 (written from scratch)** and **TF-IDF**, fuses both rankings with **Reciprocal Rank Fusion**, and answers with cited passages.

By default the answer is extractive: offline, and it cannot invent facts. Set `LLM_API_URL`, `LLM_API_KEY` and `LLM_MODEL` (any OpenAI-compatible endpoint) to let a model write the answer from the retrieved chunks, still with `[n]` citations.

```bash
pip install numpy scikit-learn
python docurag.py ask "How is indirect light approximated?"
python docurag.py eval
```

**Retrieval evaluation** (20 questions over the documentation of my other projects, [RESULTS.md](RESULTS.md)): BM25 Recall@5 85 %, MRR 0.74; TF-IDF 80 % / 0.70; hybrid 80 % / 0.72. On this small, technical corpus BM25 alone is best; fusion helps more on larger and more varied corpora, which is why it stays configurable.

Next: dense embeddings (multilingual sentence transformers) as a third ranker, and a re-ranker.
