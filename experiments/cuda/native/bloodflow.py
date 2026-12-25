"""Paired timings and greedy-ID differential checks. Pass absolute GGUF path."""
import os,sys,random,json,subprocess,hashlib,time,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
model=Path(sys.argv[1]).resolve()
rng=random.Random(3017)
def run(b,p,steps,opts):
    env={k:v for k,v in os.environ.items() if not k.startswith('BF_')}
    env.update({'BF_'+o:'1' for o in opts.split('+') if o!='base'})
    tokens=[1,450,7483,310,3444,338,3681,29889,13]
    prefix=([1]+tokens[1:]*256)[:p]
    cmd=[root/'build/ndcuda.exe',model,str(b),str(steps),str(min(b,4)),'split',*map(str,prefix+[338])]
    t=time.perf_counter()
    res=subprocess.run(cmd,capture_output=True,check=True,timeout=120,env=env)
    wall=time.perf_counter()-t
    lines=res.stdout.decode().splitlines()
    ids=[list(map(int,l.split())) for l in lines if l and l[0].isdigit()]
    assert len(ids)==steps and all(len(r)==b for r in ids)
    def get(label):return float(next(l.split()[1] for l in lines if l.startswith(label)))
    return dict(b=b,p=p,steps=steps,variant=opts,wall=wall,pp=get('prefill_ms'),tps=(steps-4)*b*1000/get('elapsed_ms'),digest=hashlib.sha256(str(ids).encode()).hexdigest()),ids
def suite(p,b,steps,variants,repeats):
    cases=[]
    for i in range(repeats):
        order=variants.split()
        rng.shuffle(order)
        for v in order:
            row,ids=run(b,p,steps,v)
            cases.append((dict(row,trial=i),ids))
    base=next(ids for r,ids in cases if r['variant']=='base')
    for row,ids in cases:
        row['changed']=sum(x!=y for a,c in zip(base,ids) for x,y in zip(a,c))
        if 'TENSOR' not in row['variant']:assert ids==base,row
    for v in variants.split():
        sel=[r for r,_ in cases if r['variant']==v]
        print(b,p,v,*[round(statistics.median(r[k] for r in sel),2) for k in ('pp','tps','wall','changed')],flush=True)
    return [r for r,_ in cases]
if __name__=='__main__':
    rows=[]
    for args in [(5,16,24,'base GRAPH TENSOR GRAPH+TENSOR',5),(5,8,24,'base GRAPH TENSOR',5),(5,1,24,'base GRAPH',5),(512,16,10,'base PREFILL PREFILL+TENSOR_PP',3)]:
        rows.extend(suite(*args))
        (root/'bloodflow.json').write_text(json.dumps(rows,indent=1))
