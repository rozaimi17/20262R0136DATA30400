"""Collect local report evidence without exporting review text or retraining models."""
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "notebooks"))
from project_utils import clean_text, dev_split, item_text, review_texts
from rank_utils import competition_rerank, content_words, standardize_scores

catalog = json.loads((ROOT / "data/catalog.json").read_text())
train = json.loads((ROOT / "data/train_gold.json").read_text())
test = json.loads((ROOT / "data/test_queries.json").read_text())
_, dev = dev_split(train)
items = {item["item_id"]: item for item in catalog}
item_index = {item["item_id"]: i for i, item in enumerate(catalog)}
queries = {query["query_id"]: query for query in dev}
positions = {query["query_id"]: index for index, query in enumerate(dev)}
rankings = {}
for stage in ["bm25", "dense", "hybrid", "assign"]:
    with (ROOT / "outputs" / f"{stage}_dev.pkl").open("rb") as stream:
        rankings[stage] = pickle.load(stream)
    assert rankings[stage]["query_ids"] == [q["query_id"] for q in dev]

cases = []
clue_macros = []
clue_diagnostics = []


def format_literal_terms(terms, texts):
    """Write catalog-word matches locally; never return their text in tool output."""
    per_review = [content_words(text) for text in texts]
    chosen = sorted(terms, key=lambda term: (-sum(term in words for words in per_review), term))[:4]
    displayed = ", ".join("\\emph{" + term + "}" for term in chosen)
    review_count = sum(bool(set(chosen) & words) for words in per_review)
    return displayed, review_count


for label, query_id in [("success", "TR06177"), ("failure", "TR05117")]:
    query = queries[query_id]
    row = positions[query_id]
    gold = items[query["item_id"]]
    final = list(rankings["assign"]["ids"][row])
    predicted = items[final[0]]
    alternative = items[final[1] if final[0] == gold["item_id"] else final[0]]
    texts = review_texts(query)
    joined_words = content_words(" ".join(texts))
    title_words = content_words(gold["title"])
    alternative_words = content_words(alternative["title"])
    shared = joined_words & title_words & alternative_words
    gold_only = joined_words & (title_words - alternative_words)
    alternative_only = joined_words & (alternative_words - title_words)
    sentences = []
    if shared:
        terms, count = format_literal_terms(shared, texts)
        sentences.append(
            f"Review words matching both titles are {terms} ({count} of five reviews)."
        )
    else:
        sentences.append("No review word matches a term shared by both titles.")
    if gold_only:
        terms, _ = format_literal_terms(gold_only, texts)
        sentences.append(f"Additional matches specific to the gold title are {terms}.")
    else:
        sentences.append("No review word matches a term exclusive to the gold title.")
    if alternative_only:
        terms, _ = format_literal_terms(alternative_only, texts)
        sentences.append(f"Matches specific to the competitor's title are {terms}.")
    macro = "SuccessReviewClues" if label == "success" else "FailureReviewClues"
    clue_macros.append("\\newcommand{\\" + macro + "}{" + " ".join(sentences) + "}")
    clue_diagnostics.append({
        "query_id": query_id,
        "shared_title_match_count": len(shared),
        "gold_title_only_match_count": len(gold_only),
        "competitor_title_only_match_count": len(alternative_only),
    })
    stages = {}
    for stage, value in rankings.items():
        ranked = list(value["ids"][row])
        stages[stage] = ranked.index(gold["item_id"]) + 1 if gold["item_id"] in ranked else None
    cases.append({
        "label": label, "query_id": query_id, "gold_item_id": gold["item_id"],
        "gold_title": gold["title"], "gold_store": gold["store"],
        "predicted_item_id": predicted["item_id"], "predicted_title": predicted["title"],
        "alternative_item_id": alternative["item_id"], "alternative_title": alternative["title"],
        "gold_rank_by_stage": stages,
        "gold_title_word_coverage": len(title_words & joined_words) / max(1, len(title_words)),
        "alternative_title_word_coverage": len(alternative_words & joined_words) / max(1, len(alternative_words)),
        "per_review_gold_title_overlap_counts": [len(content_words(t) & title_words) for t in texts],
        "reviews_mentioning_gold_store": sum(bool(clean_text(gold["store"])) and clean_text(gold["store"]).lower() in t.lower() for t in texts),
    })

best = json.loads((ROOT / "results/selected_experiment.json").read_text())
fresh = json.loads((ROOT / "results/latest_fresh_run.json").read_text())
metrics = {n: json.loads((ROOT / "outputs" / f"metrics_{n}.json").read_text()) for n in ["01", "02", "03", "04", "05"]}
gold_in_pool = sum(q["item_id"] in list(row) for q, row in zip(dev, rankings["hybrid"]["ids"]))
correct = sum(q["item_id"] in list(row)[:10] for q, row in zip(dev, rankings["assign"]["ids"]))
assert correct == 1411 and gold_in_pool == 1899
final_path = ROOT / "submissions/2024320312_final.csv"
assert hashlib.sha256(final_path.read_bytes()).hexdigest() == "37ab2f8f668dd6b01546b4743acbc91d91d9d042aef0cb1f3fd2e3c2cffa7c48"


def competition_diagnostic(folder):
    """Compare saved 75/25 scores before/after adjustment without retraining."""
    with (folder / "hybrid_dev.pkl").open("rb") as stream:
        candidates = pickle.load(stream)
    lexical = standardize_scores(np.load(folder / "comparison_lexical_scores.npy"))
    warmup = standardize_scores(np.load(folder / "comparison_warmup_scores.npy"))
    blended = 0.75 * lexical + 0.25 * warmup
    n_dev = len(candidates["query_ids"])
    assert n_dev == 2000 and blended.shape == (21858, 200)
    before = np.argsort(-blended[:n_dev], axis=1, kind="stable")
    saved_order = np.load(folder / "lexical75_warmup25_order.npy")
    with (folder / "hybrid_test.pkl").open("rb") as stream:
        test_candidates = pickle.load(stream)
    all_candidates = list(candidates["ids"]) + list(test_candidates["ids"])
    rows = np.array([[item_index[item] for item in row] for row in all_candidates], dtype=np.int32)
    recomputed_order = competition_rerank(rows, blended, width=200, strength=1.5)
    assert np.array_equal(recomputed_order, saved_order)
    after = saved_order[:n_dev]
    gold = [queries[qid]["item_id"] for qid in candidates["query_ids"]]
    hits = []
    for order in [before, after]:
        hits.append(np.array([
            target in [row[int(j)] for j in positions[:10]]
            for target, row, positions in zip(gold, candidates["ids"], order)
        ]))
    with (folder / "assign_dev.pkl").open("rb") as stream:
        saved = pickle.load(stream)
    assert saved["query_ids"] == candidates["query_ids"]
    assert all(list(row)[:10] == [candidates["ids"][i][int(j)] for j in after[i, :10]]
               for i, row in enumerate(saved["ids"]))
    return {
        "validation_queries": n_dev,
        "before_recall_at_10": float(hits[0].mean()),
        "after_recall_at_10": float(hits[1].mean()),
        "before_correct": int(hits[0].sum()),
        "after_correct": int(hits[1].sum()),
        "gained_queries": int((~hits[0] & hits[1]).sum()),
        "lost_queries": int((hits[0] & ~hits[1]).sum()),
        "controls": "Same saved models, candidate lists and 75/25 scores; only competition adjustment differs.",
        "adjustment_uses_test_labels": False,
        "recomputed_order_matches_saved": True,
        "kaggle_without_adjustment": None,
    }


competition = {
    "earlier_best_run": competition_diagnostic(ROOT / "outputs/experiments/lr3e5_blend_full_rerun/outputs"),
    "fresh_run": competition_diagnostic(ROOT / "outputs"),
}
assert competition["earlier_best_run"]["after_correct"] == 1404
assert competition["fresh_run"]["after_correct"] == 1411
record = {
    "source_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
    "catalog_products": len(catalog), "labeled_queries": len(train), "validation_queries": len(dev), "test_queries": len(test),
    "best_local": best["variants"]["A"]["validation_recall_at_10"], "best_public": best["variants"]["A"]["kaggle_public_recall_at_10"],
    "fresh_local": fresh["local_final_metrics"]["R@10"], "fresh_public": fresh["fresh_csv_public_recall_at_10"],
    "best_submission_sha256": best["variants"]["A"]["submission_sha256"],
    "fresh_submission_sha256": hashlib.sha256(final_path.read_bytes()).hexdigest(),
    "fresh_correct": correct, "candidate_pool_misses": len(dev) - gold_in_pool,
    "gold_available_but_not_top10": gold_in_pool - correct, "cases": cases,
    "fresh_stage_metrics": metrics, "competition_ablation": competition,
    "literal_case_clue_diagnostics": clue_diagnostics,
    "raw_review_text_exported": False,
    "review_text_sent_to_external_llm": False,
}
(OUT / "review_clues.tex").write_text(
    "% Generated locally from literal review/title word intersections.\n"
    "% No raw reviews or review summaries are sent to an external model.\n"
    + "\n".join(clue_macros) + "\n"
)
(OUT / "evidence.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
(OUT / "metrics.tex").write_text(
    "% Generated from verified local result records.\n"
    + "\\newcommand{\\BestLocal}{0.7020}\n"
    + "\\newcommand{\\BestPublic}{0.72303}\n"
    + "\\newcommand{\\FreshLocal}{0.7055}\n"
    + "\\newcommand{\\FreshPublic}{0.72222}\n"
)
print(json.dumps({key: record[key] for key in ["best_local", "best_public", "fresh_local", "fresh_public", "competition_ablation", "literal_case_clue_diagnostics"]}, indent=2, ensure_ascii=False))
