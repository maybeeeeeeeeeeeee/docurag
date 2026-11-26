# NomenCode — offline coding of free-text answers to an official nomenclature

Public re-implementation of the approach I built during my internship at the Haut-Commissariat au Plan (Morocco, summer 2026): survey respondents describe their job in their own words (French, Arabic or Moroccan Darija, often with typos), and the engine proposes the right code of the official classification.

The original data are confidential. This repository uses a **43-code sample** (ISCO-08 unit groups with French / Arabic labels and Arabizi synonyms) and **69 held-out answers** written to look like survey responses.

## Approach

1. **Normalisation** – lowercase, Latin accents removed, Arabic script and Arabizi digits (3, 7, 9) kept, filler words dropped (`je travaille comme`, `khdam f`).
2. **TF-IDF on character n-grams (2–5)** – tolerant to typos and spelling variants (`trisyan` / `trissian`), builds a shortlist of 25 candidates.
3. **RapidFuzz token-set ratio** – rewards shared words whatever their order.
4. **Fusion** – `0.6 × TF-IDF + 0.4 × fuzzy`, best variant per code, top-3 returned with the closest variant as explanation.

No API, no GPU, no internet: it runs on an office laptop, which mattered for a public administration.

## Results on the sample (`python evaluate.py`)

| Scorer | Set | Top-1 | Top-3 | Median latency |
|---|---|---|---|---|
| hybrid | clean (69) | 95.7 % | 100 % | ~1 ms |
| hybrid | noisy (345) | 93.6 % | 99.7 % | ~1 ms |
| TF-IDF only | clean / noisy | 97.1 % / 94.2 % | 100 % / 99.7 % | ~1 ms |
| RapidFuzz only (on the TF-IDF shortlist) | clean / noisy | 97.1 % / 93.3 % | 100 % / 99.1 % | ~1 ms |

On this small sample the fusion does not beat each component: the classes are few and well separated. The fusion paid off on the full nomenclature (4 052 professions, 1 800 noisy test sentences: 90 % Top-1, 97 % Top-3), where many labels share words. Full report and remaining errors: [`RESULTS.md`](RESULTS.md).

## Run

```bash
pip install scikit-learn rapidfuzz flask numpy
python evaluate.py        # metrics + RESULTS.md
python app.py             # http://127.0.0.1:5000  and  /api/code?q=chifour%20taxi
```

## Structure

```
nomencode/engine.py          normalisation, TF-IDF index, fusion scorer
data/nomenclature_sample.csv codes, French / Arabic labels, synonyms
data/test_queries.csv        held-out answers with gold codes
evaluate.py                  Top-1 / Top-3, noise simulation, ablation
app.py, templates/           Flask UI and JSON API
```

## Next steps

Tune the fusion weight on a separate validation set, add a "no confident match" threshold that routes answers to a human coder, and try multilingual sentence embeddings as a third signal when a GPU is available.
