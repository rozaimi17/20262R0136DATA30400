"""Prepare local corpus representations. No review text leaves this process.
"""
import html
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from nltk.stem.snowball import EnglishStemmer
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer

ROOT = Path(__file__).resolve().parents[1]          # notebooks/challenger/
PROJECT = ROOT.parents[1]                           # main project
DATA = PROJECT / 'data'
CACHE = PROJECT / 'outputs' / 'challenger' / 'cache'
OUT = PROJECT / 'outputs' / 'challenger' / 'results'
stemmer = EnglishStemmer()
stem = lru_cache(maxsize=200000)(stemmer.stem)
word_pattern = re.compile(r"[a-z]+|[0-9]+(?:\.[0-9]+)?")
tag_pattern = re.compile(r"<[^>]{1,120}>")


def clean(value):
    value = unicodedata.normalize("NFKD", html.unescape(value or "")).lower()
    return " ".join(stem(w) for w in word_pattern.findall(tag_pattern.sub(" ", value)))


def json_data(name):
    with (DATA / (name + '.json')).open() as f:
        return json.load(f)


def save(name, matrix):
    matrix = matrix.tocsr()
    matrix.sort_indices()
    sparse.save_npz(CACHE / (name + '.npz'), matrix, compressed=False)


def load(name):
    return sparse.load_npz(CACHE / (name + '.npz'))


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cat = json_data('catalog')
    product_ids = [x['item_id'] for x in cat]
    lookup = {v:i for i,v in enumerate(product_ids)}
    fields = {key:[clean(x[key]) for x in cat] for key in ('title','store','features','description')}
    del cat
    train = json_data('train_gold')
    gold = [lookup[x['item_id']] for x in train]
    cats = [x['category_path'] for x in train]
    queries = train + json_data('test_queries')
    ids = [x['query_id'] for x in queries]
    reviews = [clean(r['text']) for q in queries for r in q['reviews']]
    assert len(reviews) == 5*len(ids)
    del train, queries
    np.savez(CACHE/'ids.npz', products=product_ids, queries=ids, gold=gold, categories=cats)
    from itertools import chain
    vectorizer = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=2, dtype=np.float32)
    vectorizer.fit(chain(*fields.values(), reviews))
    bigram = HashingVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                               ngram_range=(2,2), n_features=2**20, alternate_sign=False, norm=None, dtype=np.float32)
    for name, texts in list(fields.items()) + [('reviews',reviews)]:
        print('indexing',name,flush=True)
        save(name, vectorizer.transform(texts))
        save(name+'_bi', bigram.transform(texts))

if __name__ == '__main__':
    prepare()
