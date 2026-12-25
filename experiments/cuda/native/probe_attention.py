"""Paired full decode trials: same executable and arithmetic, vary CTA grouping only."""
from pathlib import Path
import json,os,sys,subprocess,hashlib,time,random,statistics
root=Path(__file__).resolve().parent
env={k:v for k,v in os.environ.items() if not k.startswith('BF_')}
env.update(BF_Q4='1',BF_PREFILL='1',BF_OUTPUT='1')
rng=random.Random(741)
results=[]
for p in (512,5):
    tokens=([1]+[450,7483,310,3444,338,3681,29889,13]*64)[:p]+[338]
    for trial in range(5):
        groups=[1,2,4]
        rng.shuffle(groups)
        for group in groups:
            args=[root/'build/ndcuda.exe',Path(sys.argv[1]).resolve(),'16','36',str(group),'split',*map(str,tokens)]
            start=time.perf_counter()
            res=subprocess.run(args,capture_output=True,check=True,env=env,timeout=120)
            wall=time.perf_counter()-start
            lines=res.stdout.decode().splitlines()
            ids=[list(map(int,l.split())) for l in lines if l and l[0].isdigit()]
            assert len(ids)==36 and all(len(row)==16 for row in ids)
            digest=hashlib.sha256(str(ids).encode()).hexdigest()
            if results and results[-1]['p']==p:assert digest==results[-1]['digest']
            ms=float(next(l.split()[1] for l in lines if l.startswith('elapsed_ms ')))
            results.append(dict(p=p,group=group,trial=trial,tps=512000/ms,wall=wall,digest=digest))
        print(p,trial,[(r['group'],round(r['tps'])) for r in results[-3:]],flush=True)
        Path('attention_groups.json').write_text(json.dumps(results,indent=1))
    for group in [1,2,4]:
        print(p,group,statistics.median(r['tps'] for r in results if r['p']==p and r['group']==group),flush=True)
