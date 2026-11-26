#!/usr/bin/env bash
# Reproduce the final Kaggle submission (submissions/2024320312_final.csv) from data/ in one command:
#     pip install -r requirements.txt && bash run_all.sh
# Executes the notebooks top to bottom, in order, saving the outputs inside the notebooks.
# Stops at the first failing cell. Notebook 05 (Part E) rebuilds the challenger on the CPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-4}"

for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
    [[ -f "$ROOT/data/$f" ]] || { echo "missing data/$f (see README)"; exit 1; }
done
mkdir -p "$ROOT/outputs" "$ROOT/submissions"
cd "$ROOT/notebooks"

START=$(date +%s)
for nb in 00_data_exploration 01_bm25 02_dense_retrieval 03_category 04_rerank_ltr 05_self_training 06_final_pipeline; do
    T0=$(date +%s)
    echo "=== $(date '+%H:%M:%S') running ${nb}.ipynb"
    "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "${nb}.ipynb"
    echo "    done in $(( ($(date +%s) - T0) / 60 )) min"
done

FINAL="$ROOT/submissions/2024320312_final.csv"
echo "=== all notebooks done in $(( ($(date +%s) - START) / 60 )) min"
echo "=== $FINAL"
"$PY" - "$FINAL" <<'PYEOF'
import hashlib, sys
print("md5:", hashlib.md5(open(sys.argv[1], "rb").read()).hexdigest())
PYEOF
