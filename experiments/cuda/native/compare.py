"""Same GGUF, prompt, suffix IDs, greedy sampling, warmup and timed steps."""
import json,sys,subprocess,random,statistics,time
from pathlib import Path
model,bin_dir=map(lambda p:Path(p).resolve(),sys.argv[1:3])
root=Path(__file__).resolve().parent
rng=random.Random(741)
prompt=[1,450,7483,310,3444,338]
rows=[]
def run(mode,b,prompt,steps):
    exe=root/'build'/('ref.exe' if mode=='llama' else 'ndcuda.exe')
    args=[exe,model,str(b),str(steps),str(1 if b==1 else 4),'baseline' if mode=='base' else 'split',*map(str,prompt)]
    start=time.perf_counter()
    res=subprocess.run(args,cwd=bin_dir if mode=='llama' else root,capture_output=True,timeout=120)
    if res.returncode:
        raise RuntimeError(mode,res.returncode,res.stderr[-500:])
    if mode=='llama' and b'offloaded 23/23' not in res.stderr:
        raise RuntimeError('Check GPU offload', [l for l in res.stderr.splitlines() if b'offload' in l])
    lines=res.stdout.decode().splitlines()
    ms=float(next(l.split()[1] for l in lines if l.startswith('elapsed_ms ')))
    tokens=[list(map(int,l.split())) for l in lines if l.strip() and l[0].isdigit()]
    assert len(tokens)==steps and all(len(t)==b for t in tokens)
    return dict(mode=mode,b=b,ms=ms,tps=(steps-4)*b*1000/ms,wall=time.perf_counter()-start,ids=tokens)
if __name__=='__main__':
    for r in range(5):
        cases=[(b,m) for b in (1,8,16) for m in ['llama','reuse','base'] if b>1 or m!='base']
        rng.shuffle(cases)
        for b,m in cases:
            row=run(m,b,prompt,20)
            rows.append(dict(round=r,**row))
            print(r,b,m,round(row['tps'],2),flush=True)
            (root/'decode.json').write_text(json.dumps(rows,indent=1))
        for b in (1,8,16):
            by={x['mode']:x['ids'] for x in rows if x['round']==r and x['b']==b}
            if b>1: assert by['base']==by['reuse']
    for b,m in sorted(cases):
        print(b,m,statistics.median(x['tps'] for x in rows if x['b']==b and x['mode']==m))
