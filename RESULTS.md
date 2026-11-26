# DocuRAG retrieval evaluation

Corpus: 35 chunks from 4 files. Questions: 20 (a hit = a retrieved chunk containing the expected passage).

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 65% | 80% | 85% | 0.74 |
| tfidf | 60% | 70% | 80% | 0.70 |
| hybrid | 60% | 75% | 80% | 0.72 |
