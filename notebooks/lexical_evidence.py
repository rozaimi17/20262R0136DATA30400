"""Field-specific lexical evidence for the existing hybrid candidate lists."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from project_utils import item_text, query_text, stem_clean


class LexicalEvidence:
    """Measure rare term overlap in titles, stores and product descriptions."""

    def __init__(self, catalog):
        self.item_rows = {item["item_id"]: i for i, item in enumerate(catalog)}
        self.fields = []
        field_specs = (
            (("title",), (1, 2)),
            (("store",), (1, 1)),
            (("features", "description"), (1, 1)),
        )
        for names, ngrams in field_specs:
            vectorizer = CountVectorizer(
                ngram_range=ngrams, token_pattern=r"(?u)\b\w+\b",
                min_df=2, binary=True, dtype=np.float32,
            )
            docs = (stem_clean(item_text(item, names)) for item in catalog)
            matrix = vectorizer.fit_transform(docs).tocsr()
            frequency = np.asarray(matrix.sum(axis=0)).ravel()
            idf = np.log1p(len(catalog) / (frequency + 1))
            weighted = matrix.multiply(idf).tocsr()
            totals = np.asarray(weighted.sum(axis=1)).ravel().clip(1)
            self.fields.append((vectorizer, idf, weighted, totals))

    def augment(self, base, queries, candidates):
        """Append raw and per-query standardized lexical evidence to LTR features."""
        rows = np.array([[self.item_rows[item] for item in row] for row in candidates], dtype=np.int32)
        evidence = np.empty((*rows.shape, 5 * len(self.fields)), dtype=np.float32)
        texts = [stem_clean(query_text(query)) for query in queries]
        for i, (vectorizer, idf, weighted, field_totals) in enumerate(self.fields):
            query_matrix = vectorizer.transform(texts).tocsr()
            query_totals = np.asarray(query_matrix.multiply(idf).sum(axis=1)).ravel().clip(1)
            for start in range(0, len(rows), 64):
                batch = rows[start:start + 64]
                items = batch.ravel()
                queries_here = np.repeat(np.arange(start, start + len(batch)), rows.shape[1])
                overlap = query_matrix[queries_here].multiply(weighted[items]).tocsr()
                mass = np.asarray(overlap.sum(axis=1)).ravel()
                rarest = np.asarray(overlap.max(axis=1).toarray()).ravel()
                signals = np.stack(
                    (mass / field_totals[items], mass / query_totals[queries_here],
                     rarest, np.log1p(np.diff(overlap.indptr)), np.log1p(mass)),
                    axis=-1,
                )
                evidence[start:start + len(batch), :, 5 * i:5 * i + 5] = signals.reshape(*batch.shape, 5)
        relative = (evidence - evidence.mean(axis=1, keepdims=True)) / np.maximum(
            evidence.std(axis=1, keepdims=True), 0.005
        )
        return np.concatenate((base, evidence, relative), axis=2)
