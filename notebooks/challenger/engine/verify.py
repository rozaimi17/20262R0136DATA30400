"""Check final CSVs against the actual ordered test queries and full product catalog.
"""
import csv
import hashlib
import json
from pathlib import Path

from prepare import DATA,OUT,json_data


def verify():
    queries=[row['query_id'] for row in json_data('test_queries')]
    catalog={row['item_id'] for row in json_data('catalog')}
    assert len(set(queries))==len(queries)==19858 and len(catalog)==50000
    header=['query_id']+[f'item_id_{i}' for i in range(1,11)]
    log={}
    for name in ['bm25.csv','dense.csv','learning_to_rank.csv','2024320312_final.csv']:
        path=OUT/name
        with path.open(newline='') as f:
            reader=csv.reader(f)
            assert next(reader)==header,name
            n=0
            for n,(query,row) in enumerate(zip(queries,reader,strict=True),1):
                assert row[0]==query and len(row)==11,name
                assert len(set(row[1:]))==10 and set(row[1:])<=catalog,name
        log[name]={'rows':n,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}
    checksums={f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in sorted(DATA.iterdir()) if f.suffix in ('.json','.txt')}
    (OUT/'verification.json').write_text(json.dumps({'predictions':log,'inputs':checksums},indent=2))
    print('Verified all four files:',n,'ordered queries and ten distinct catalog IDs per query.')

if __name__=='__main__':
    verify()
