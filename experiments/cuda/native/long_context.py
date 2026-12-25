"""Paired longer-prefix test. Keep separate from the short prompt benchmark."""
from compare import run,root,rng
import json,statistics
# Deterministic token workload. Only used for throughput, not language quality.
tokens=[1]+([450,7483,310,3444,338,3681,29889,13]*64)[:511]+[338]
rows=[]
for r in range(3):
    variants=['reuse','llama']
    rng.shuffle(variants)
    for mode in variants:
        result=run(mode,16,tokens,20)
        result.pop('ids')
        rows.append(dict(round=r,prefix=512,**result))
        print(mode,r,result['tps'],flush=True)
        (root/'long.json').write_text(json.dumps(rows,indent=2))
for m in variants:print(m,statistics.median(r['tps'] for r in rows if r['mode']==m))
