"""Paired native/llama.cpp trials, 4 untimed steps and 32 timed steps."""
from compare import run as reference
from bloodflow import run,root,rng,json,statistics,hashlib
results=[]
for b,p in [(16,5),(8,5),(1,5),(16,512)]:
    inp=([1]+[450,7483,310,3444,338,3681,29889,13]*64)[:p]+[338]
    case=[]
    for trial in range(5 if p==5 else 3):
        order=['control','packed','llama']
        rng.shuffle(order)
        ids={}
        for mode in order:
            if mode=='llama':
                result=reference('llama',b,inp,36)
                ids[mode]=result.pop('ids')
                result.update(variant=mode,p=p,digest=hashlib.sha256(str(ids[mode]).encode()).hexdigest())
            else:
                result,ids[mode]=run(b,p,36,'PREFILL+OUTPUT'+('+Q4' if mode=='packed' else ''))
            case.append(dict(result,trial=trial,engine=mode))
        assert ids['packed']==ids['control'],(b,p,trial)
        diff=sum(i!=j for r,s in zip(ids['packed'],ids['llama']) for i,j in zip(r,s))
        case[-1]['ref_diff']=diff
        print(b,p,trial,[(v['engine'],round(v['tps'],1)) for v in case[-3:]],diff,flush=True)
        (root/'q4_compare.json').write_text(json.dumps(results+case,indent=1))
    results.extend(case)
    for mode in order:
        subset=[r for r in case if r['engine']==mode]
        print('median',b,p,mode,*[round(statistics.median(r[k] for r in subset),3) for k in ('tps','wall')],flush=True)
