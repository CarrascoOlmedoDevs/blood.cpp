"""Paired external comparison. Requires the b12986 test adapter."""
import hashlib
from compare import run as llama
from bloodflow import run,root,rng,json,statistics
rows=[]
for b,p in [(1,5),(8,5),(16,5),(16,512)]:
    inp=([1]+[450,7483,310,3444,338,3681,29889,13]*64)[:p]+[338]
    case=[]
    for trial in range(3):
        order=['native','llama']
        rng.shuffle(order)
        for engine in order:
            if engine=='llama':
                ref=llama('llama',b,inp,24)
                refids=ref.pop('ids')
            else:
                result,ids=run(b,p,24,'PREFILL+OUTPUT')
        diff=sum(i!=j for u,v in zip(ids,refids) for i,j in zip(u,v))
        case.append(dict(result,trial=trial,reference_tps=ref['tps'],reference_wall=ref['wall'],
                         reference_digest=hashlib.sha256(str(refids).encode()).hexdigest(),
                         differing_positions=diff))
    rows.extend(case)
    print(b,p,*[round(statistics.median(r[k] for r in case),2) for k in ('tps','reference_tps','wall','reference_wall','differing_positions')],flush=True)
    (root/'matched.json').write_text(json.dumps(rows,indent=1))
