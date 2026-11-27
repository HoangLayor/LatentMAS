import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import sys
from huggingface_hub import HfApi
from datasets import load_dataset

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'upstream'))
from data import load_arc_challenge

info=HfApi().dataset_info('allenai/ai2_arc')
ds=load_dataset('allenai/ai2_arc','ARC-Challenge',split='test')
rows=list(itertools.islice(load_arc_challenge('test'),128))
for index,row in enumerate(rows):
    row['sample_index']=index
    row['question_sha256']=hashlib.sha256(row['question'].encode()).hexdigest()
    assert row['gold'] in ['a','b','c','d']
assert len(rows)==128
(root/'samples.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
(root/'dataset.json').write_text(json.dumps({'repo_id':'allenai/ai2_arc','revision_at_preparation':info.sha,'config':'ARC-Challenge','split':'test','total_rows':len(ds),'fingerprint':ds._fingerprint,'selection':'first 128 in original upstream loader order','manifest_sha256':hashlib.sha256((root/'samples.json').read_bytes()).hexdigest(),'cache_files':ds.cache_files},indent=2))
print('Prepared 128 samples',flush=True)
