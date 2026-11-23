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

Run the notebooks in order (Kernel → Restart & Run All). All random seeds are fixed to 42.

| Notebook | Module | Purpose |
|---|---|---|
| `notebooks/00_data_exploration.ipynb` | 0 | Data exploration, dev split, Recall@10, random baseline |
| `notebooks/01_bm25.ipynb` | 1 | BM25 retrieval, query formulation, tuning, candidate lists |
| `notebooks/02_dense_retrieval.ipynb` | 2 | Zero-shot and fine-tuned dense retrieval, BM25 + dense hybrid |
| `notebooks/03_category.ipynb` | 3 | Category classifiers (label embeddings + label GCN), category-match score |
| `notebooks/04_rerank_ltr.ipynb` | 4 | Learning-to-rank reranker |
| `notebooks/05_self_training.ipynb` | 5 | Self-training on test reviews, ablations |
| `notebooks/06_final_pipeline.ipynb` | 6 | Final run, `2024320312_final.csv`, results table, case studies |

`notebooks/project_utils.py` holds the helpers shared by all notebooks (loading, dev split, Recall@k, saving, submission writer).

Kaggle prediction files are written to `submissions/`; intermediate results to `outputs/`.

## Repository layout

| Path | Purpose |
|---|---|
| `data/` | Provided dataset (not tracked) |
| `notebooks/` | One notebook per module |
| `outputs/` | Generated intermediate files (not tracked) |
| `submissions/` | Kaggle CSVs (not tracked) |
| `experiments.md` | Experiment log, used for the report's results table |
| `requirements.txt` | Python dependencies |
