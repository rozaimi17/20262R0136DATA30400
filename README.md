# 20262R0136DATA30400

DATA304 Big Data Analysis (Fall 2026) final project: **Which Product Are These Reviews About?**
Given five reviews of one product, return the 10 most likely product IDs from a 50,000-item catalog.
Evaluation metric: Recall@10 on Kaggle.

> **Note for the TA:** A complete training rerun may produce different predictions and scores, even with the same pipeline settings and seed 42. See the [reproducibility note and observed rerun results](#reproducibility-note-for-the-ta) below.

The previously evaluated selected Variant A scored **0.72303** on the Kaggle public leaderboard and **0.7020** on local validation. It uses initial Contriever learning rate **3e-5**, one additional supervised warm-up epoch at **1e-5**, and **75% lexical / 25% warm-up** score weighting before competition adjustment. This improves the previous selected public score of 0.71789 by 0.00514. Earlier standalone and self-training runs scored 0.71860 and 0.71537 respectively. See `experiments.md` for the recorded comparisons.

The latest full rerun (2026-12-01) deleted 15 old submission CSVs and executed all seven local notebooks again. Its fresh final validation Recall@10 is **0.7055**; Kaggle public score: **0.72222 (reported by the user)**. The fresh readings and file hashes are recorded in [`results/latest_fresh_run.json`](results/latest_fresh_run.json). The selected model settings were unchanged.

The previously evaluated experiment and its file hash are recorded in
[`results/selected_experiment.json`](results/selected_experiment.json).
Notebook 06 reads this record when assigning the final submission's public score.

| Earlier evaluated 3e-5 experiment | Validation Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| **A: 75% lexical / 25% warm-up — selected** | **0.7020** | **0.72303** |
| B: lexical-only score | 0.7000 | Pending |

## Recorded evaluations and latest fresh run

| Method | Dev Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| Default BM25 | 0.4110 | 0.43247 |
| Zero-shot dense retrieval | 0.4245 | 0.45049 |
| Fine-tuned dense retrieval, previous 2e-5 submission | 0.4465 | 0.48343 |
| Hybrid BM25 + dense, previous 2e-5 submission | 0.6030 | 0.62805 |
| Fine-tuned dense retrieval, earlier 3e-5 run | 0.4490 | Not submitted |
| Hybrid BM25 + dense, earlier 3e-5 run | 0.6070 | Not submitted |
| Previous 2e-5 warm-up + 75/25 lexical competition | 0.7025 | 0.71789 |
| **Earlier evaluated 3e-5 warm-up + 75/25 lexical competition** | **0.7020** | **0.72303** |
| Fresh fine-tuned Contriever, 3e-5 | 0.4550 | Not evaluated |
| Fresh hybrid BM25 + dense | 0.6085 | Not evaluated |
| **Fresh final, same selected configuration** | **0.7055** | **0.72222 (reported by the user)** |

Public scores belong to the exact evaluated CSV hashes. The fresh `submissions/2024320312_final.csv` has SHA-256 `37ab2f8f668dd6b01546b4743acbc91d91d9d042aef0cb1f3fd2e3c2cffa7c48`. Fresh public score: **0.72222 (reported by the user)**. The earlier evaluated Variant A scored 0.72303; a different CSV cannot inherit that score. Full comparisons are in `experiments.md`, `results/latest_fresh_run.json` and `outputs/results_table.csv`.

## Report

The current report is **7 pages, including references**, in the required ACM Small format, under Student ID **2024320312**.

- [Report PDF for LMS](report/2024320312_report.pdf)
- [Editable LaTeX source](report/report.tex)
- [Overleaf source bundle](report/2024320312_report_sources.zip)

These files contain the simplified report, clarified ranker descriptions, expanded case analysis and controlled competition ablation.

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
The completed fresh rerun saved executed outputs directly in the local notebooks.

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
Exact reproduction of the trained weights, prediction file and score has not been established for full retraining on MPS. The two completed runs below produced different rankings and scores. Confirmed Kaggle scores belong to the exact submitted CSV hashes.
The models are downloaded from Hugging Face on first use: `facebook/contriever-msmarco` and `cross-encoder/ms-marco-MiniLM-L-6-v2`.

Kaggle prediction files are written to `submissions/`; intermediate results to `outputs/`.

## Reproducibility note for the TA

`run_all.sh` retrains the models and generates a new submission. A full rerun may therefore produce a different result from a previously evaluated file, even when the dataset, pipeline configuration and random seed are unchanged. Our observed results are:

| Run with the same selected configuration | Local Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| Earlier evaluated run | 0.7020 | **0.72303** |
| Full notebook rerun on 2026-12-01 | **0.7055** | 0.72222 |

Both runs used the same dataset hashes, seed 42, one initial Contriever epoch at learning rate 3e-5, one supervised warm-up epoch at 1e-5 on 4,000 labeled anchors, the 75% lexical / 25% warm-up blend, and the same competition settings. All train/dev/test BM25 candidate lists matched. The retrained dense and warm-up model weights differed.

Fixing random seeds controls sources of randomness, but does not by itself ensure that every numerical operation is deterministic. PyTorch documents additional controls for nondeterministic algorithms in its [reproducibility guidance](https://docs.pytorch.org/docs/2.15/notes/randomness.html). GPU numerical nondeterminism is a possible explanation for the observed training variation; we have not isolated a specific operation as its cause. These two runs document an observed limitation, not a guaranteed score range.

Local validation and Kaggle public evaluation use different queries: the fresh run gained seven correct validation queries overall, while its public score decreased by 0.00081. Therefore, a local improvement does not guarantee a public-score improvement.

For assessment, please distinguish the **previously evaluated best file (0.72303)** from the **fresh full-rerun file (0.72222)**. Their exact SHA-256 hashes and reported scores are recorded in [`results/selected_experiment.json`](results/selected_experiment.json) and [`results/latest_fresh_run.json`](results/latest_fresh_run.json). A newly generated CSV should be evaluated separately rather than assigned either earlier score automatically. Further evidence is in [`experiments.md`](experiments.md).

## Repository layout

Saved files are organized into the current pipeline outputs and one preserved best-run archive. The latter remains at `outputs/experiments/lr3e5_blend_full_rerun/` so its evaluated submission and trained artifacts stay separate from fresh retraining.

Retired experiment settings, scores and source code are consolidated in [one historical archive](results/experiment_history.zip). Their unused trained checkpoints, bulk predictions, old project copies and caches were removed. The [cleanup record](results/cleanup_manifest.json) lists the changes and verification. Notebook 05 now saves final predictions once as `assign_dev.pkl` / `assign_test.pkl`; notebook 06 saves one copy of each final framework and results image. These storage changes were checked against all 21,858 existing query rankings without retraining or creating submissions.

| Path | Purpose |
|---|---|
| `data/` | Provided dataset (not tracked) |
| `notebooks/` | One explained notebook per module, plus shared Python helpers |
| `outputs/` | Generated intermediate files (ignored), plus the published results table and selected figures |
| `submissions/` | Kaggle CSVs (not tracked) |
| `experiments.md` | Experiment log, used for the report's results table |
| `report/` | Current report PDF, editable LaTeX sources and checked numerical evidence |
| `results/` | Evaluated-score records, compact historical experiment archive and cleanup verification |
| `run_all.sh` | Executes all notebooks in order |
| `requirements.txt` | Python dependencies |
