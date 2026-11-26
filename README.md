# 20262R0136DATA30400

DATA304 Big Data Analysis (Fall 2026) final project: **Which Product Are These Reviews About?**
Given five reviews of one product, return the 10 most likely product IDs from a 50,000-item catalog.
Evaluation metric: Recall@10 on Kaggle.

## Setup

```bash
pip install -r requirements.txt
```

Place the four provided dataset files in `data/`. They are not tracked by git.

```
data/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

## Notebooks

Run the notebooks in order (Kernel → Restart & Run All), or use `run_all.sh`. All random seeds are fixed to 42.

| Notebook | Module | Purpose |
|---|---|---|
| `notebooks/00_data_exploration.ipynb` | 0 | Data exploration, dev split, Recall@10, random baseline |
| `notebooks/01_bm25.ipynb` | 1 | Field BM25 (challenger method): stemmed title / body / store indexes, words + word pairs; candidate lists |
| `notebooks/02_dense_retrieval.ipynb` | 2 | Dense retrieval with the challenger's word encoder (SVD init + contrastive training on part A), BM25 + dense hybrid |
| `notebooks/03_category.ipynb` | 3 | Category classifiers (label embeddings + label GCN), category-match score |
| `notebooks/04_rerank_ltr.ipynb` | 4 | Learning-to-rank reranker, fine-tuned cross-encoder |
| `notebooks/05_self_training.ipynb` | 5 | Self-training, ablations, one-to-one assignment; challenger rebuild (Part E) and fusion with it (Part F) |
| `notebooks/06_final_pipeline.ipynb` | 6 | Final system choice, `2024320312_final.csv`, results table, case studies |

Helper notebooks, loaded by the main notebooks with `%run` (the project has no `.py` files):

| File | Contents |
|---|---|
| `notebooks/project_utils.ipynb` | Paths, seeding, loading, text cleaning and stemming, dev / LTR splits, exclusion rule, Recall@k, rank fusion, saving, submission writer |
| `notebooks/dense_utils.ipynb` | Transformer bi-encoder utilities (used only by the optional multi-task experiment in notebook 03) |
| `notebooks/rank_utils.ipynb` | Pair features for reranking, PyTorch ranker with point-/pair-/list-wise losses, review-spread features (experiment) |
| `notebooks/challenger/engine/*.ipynb` | The challenger's implementation (indexes, encoder, retrieval, evidence features, ranker), imported as modules through `notebook_loader.ipynb`. Built with Codex (AI coding assistant) as a comparison system |

## Reproduce the final submission

```bash
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` executes notebooks 00–06 in order and writes `submissions/2024320312_final.csv`.
The final system is the fusion of our pipeline with the challenger (notebook 05 Part F) when it is better on dev (notebook 06 decides).
Runtime on an Apple M4 Pro (24 GB): about 2 h 45 min for notebooks 00–05 (fine-tuning in 02, 04 and 05) plus the CPU training of the word encoders (02, 05) and the challenger rebuild (05 Part E).
GPU (MPS) training is not bit-deterministic: steps without training reproduce exactly, and a full rebuild
lands within about ±0.5 pt dev Recall@10 of the reported run (see `experiments.md`).
The cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` is downloaded from Hugging Face on first use (notebook 04).

Kaggle prediction files are written to `submissions/`; intermediate results to `outputs/`.

## Repository layout

| Path | Purpose |
|---|---|
| `data/` | Provided dataset (not tracked) |
| `notebooks/` | One notebook per module, helper notebooks, `challenger/engine/` |
| `outputs/` | Generated intermediate files (not tracked) |
| `submissions/` | Kaggle CSVs (not tracked) |
| `experiments.md` | Experiment log, used for the report's results table |
| `run_all.sh` | Runs all notebooks in order |
| `requirements.txt` | Python dependencies |
