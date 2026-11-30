# 20262R0136DATA30400

DATA304 Big Data Analysis (Fall 2026) final project: **Which Product Are These Reviews About?**
Given five reviews of one product, return the 10 most likely product IDs from a 50,000-item catalog.
Evaluation metric: Recall@10 on Kaggle.

The selected Variant A scored **0.72303** on the Kaggle public leaderboard and **0.7020** on local validation. It uses initial Contriever learning rate **3e-5**, one additional supervised warm-up epoch at **1e-5**, and **75% lexical / 25% warm-up** score weighting before competition adjustment. This improves the previous selected public score of 0.71789 by 0.00514. Earlier standalone and self-training runs scored 0.71860 and 0.71537 respectively. See `experiments.md` for the recorded comparisons.

The current experiment and evaluated file hash are recorded in
[`results/selected_experiment.json`](results/selected_experiment.json).
Notebook 06 reads this record when assigning the final submission's public score.

| New 3e-5 experiment | Validation Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| **A: 75% lexical / 25% warm-up — selected** | **0.7020** | **0.72303** |
| B: lexical-only score | 0.7000 | Pending |

## Current evaluated submissions

| Method | Fresh dev Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| Default BM25 | 0.4110 | 0.43247 |
| Zero-shot dense retrieval | 0.4245 | 0.45049 |
| Fine-tuned dense retrieval, previous 2e-5 submission | 0.4465 | 0.48343 |
| Hybrid BM25 + dense, previous 2e-5 submission | 0.6030 | 0.62805 |
| Fine-tuned dense retrieval, selected 3e-5 run | 0.4490 | Not submitted |
| Hybrid BM25 + dense, selected 3e-5 run | 0.6070 | Not submitted |
| Previous 2e-5 warm-up + 75/25 lexical competition | 0.7025 | 0.71789 |
| **Selected 3e-5 warm-up + 75/25 lexical competition** | **0.7020** | **0.72303** |

Public scores belong to their evaluated CSV hashes; intermediate 3e-5 models have no public scores yet. `submissions/2024320312_final.csv` is byte-identical to the evaluated Variant A file (SHA-256 `910fffc158a346302ed11aea89e7cf604fdec261ec0bbb7c681d6dcc8885487e`). Full comparisons are in `experiments.md` and `outputs/results_table.csv`.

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

## Pipeline notebooks

Open the notebooks in JupyterLab or VS Code and run **00 through 06** in order,
using **Restart Kernel and Run All** for each notebook. Alternatively, execute
the full sequence with `bash run_all.sh`. All random seeds remain fixed to 42.
Each notebook includes an overview, input/output descriptions and explanations
before code cells. Tables and plots display inline; plots are also saved under
`outputs/figures/`, with the final framework figure at `outputs/framework.png`.
Notebook 06 also saves a current-run results table image at `outputs/results_table.png`.
The displayed results images show the selected pipeline stages; the CSV retains
the valid historical comparisons separately.
Published figures: [results table](outputs/results_table.png),
[pipeline framework](outputs/framework.png), and
[validation chart](outputs/figures/06_final_pipeline_01_1.png).
Kernels can start in the project root or its `notebooks/` directory.
The notebooks are stored with empty outputs; running them generates local results.

| Notebook | Module | Purpose |
|---|---|---|
| `notebooks/00_data_exploration.ipynb` | 0 | Data exploration, dev split, Recall@10, random baseline |
| `notebooks/01_bm25.ipynb` | 1 | BM25 retrieval, query formulation, tuning, candidate lists |
| `notebooks/02_dense_retrieval.ipynb` | 2 | Zero-shot and fine-tuned dense retrieval (Contriever + InfoNCE), BM25 + dense hybrid |
| `notebooks/03_category.ipynb` | 3 | Category classifiers (label embeddings + label GCN), category-match score |
| `notebooks/04_rerank_ltr.ipynb` | 4 | Learning-to-rank reranker, fine-tuned cross-encoder |
| `notebooks/05_self_training.ipynb` | 5 | Supervised warm-up, ablations, lexical evidence and cross-query reranking |
| `notebooks/06_final_pipeline.ipynb` | 6 | Final system choice, `2024320312_final.csv`, results table, case studies |

Shared Python helper modules, imported by the notebooks (same role as `ir_utils.py` / `utils.py` in the assignments):

| File | Contents |
|---|---|
| `notebooks/project_utils.py` | Paths, seeding, loading, text cleaning and stemming, dev / LTR splits, exclusion rule, Recall@k, rank fusion, saving, submission writer |
| `notebooks/dense_utils.py` | Contriever encoder (mean pooling), encoding, dense search, InfoNCE fine-tuning |
| `notebooks/rank_utils.py` | Pair features, point-/pair-/list-wise ranker and competition reranking |
| `notebooks/lexical_evidence.py` | Field-specific rare-term overlap features on the existing hybrid candidates |

## Reproduce the final submission

```bash
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` executes notebooks 00–06 in order with Jupyter nbconvert, saves their executed outputs in place, and writes `submissions/2024320312_final.csv`. The launcher stops at the first failing cell.
Stage 02 fine-tunes Contriever for one epoch at learning rate 3e-5. Retrieval, category and ranker selections are held at the settings of the evaluated run. Stage 05 applies one additional supervised encoder epoch on 4,000 labeled part-A anchors at constant AdamW learning rate 1e-5, then retrains the ranker on part B. It combines 25% standardized warm-up scores with 75% standardized lexical evidence scores and applies fixed competition reranking (width 200, strength 1.5, 14 iterations). Stage 06 writes that selected ranking.
The evaluated full 3e-5 rerun completed in about 2 h 32 min on an Apple M4 Pro (24 GB), including its lexical-only comparison.
GPU (MPS) training is not bit-deterministic: steps without training reproduce exactly, and a full rebuild
can produce different rankings and scores (see `experiments.md`). The confirmed Kaggle scores belong to the submitted CSV hashes.
The models are downloaded from Hugging Face on first use: `facebook/contriever-msmarco` and `cross-encoder/ms-marco-MiniLM-L-6-v2`.

Kaggle prediction files are written to `submissions/`; intermediate results to `outputs/`.

## Repository layout

| Path | Purpose |
|---|---|
| `data/` | Provided dataset (not tracked) |
| `notebooks/` | One explained notebook per module, plus shared Python helpers |
| `outputs/` | Generated intermediate files (ignored), plus the published results table and selected figures |
| `submissions/` | Kaggle CSVs (not tracked) |
| `experiments.md` | Experiment log, used for the report's results table |
| `run_all.sh` | Executes all notebooks in order |
| `requirements.txt` | Python dependencies |
