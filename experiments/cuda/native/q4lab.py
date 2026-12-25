"""Q4_0 microbenchmarks using four actual TinyLlama matrix shapes."""
from prepare import cp,np,src,Path,read,sha,hashlib
import sys,random,json,statistics,re
model=Path(sys.argv[1])
with model.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError('wrong model')
_,tensors=read(model)
module=cp.RawModule(code=src,options=('--std=c++14','-DQ4_LAB_SWEEP=1'))
rng=np.random.default_rng(42)
order=random.Random(310)
results=[]
def bench(name,b):
    (n,rows),kind,off=tensors['blk.0.'+name+'.weight']
    assert kind==2
    size=n*rows//32*18
    w=cp.asarray(np.fromfile(model,dtype='u1',count=size,offset=off))
    packed=cp.empty_like(w)
    module.get_function('interleave')((rows*n//8//256,),(256,),(w,packed,np.int32(n)))
    x=cp.asarray(rng.normal(size=(b,n)).astype('f'))
    seed=cp.asarray(rng.normal(size=(b,rows)).astype('f'))
    y=cp.empty_like(seed)
    candidates={}
    def add(key,r,a,threads):
        f=module.get_function(key)
        args=(packed if key.startswith('p') else w,x,y,np.int32(n),np.int32(rows))
        grid=(rows//(r*threads//32),b//a)
        def launch(residual=0):
            f(grid,(threads,),(*args,np.int32(residual)))
        candidates[key+'_'+str(threads)]=launch
    add('mm' if b==1 else 'grouped',1,min(8,b),256)
    for k,r,a in re.findall(r'TILE\(([dp](\d+)x(\d+)),',Path('q4lab.cu').read_text()):
        if int(a)<=b and (b==1 or int(a)>1):
            for threads in (64,128):add(k,int(r),int(a),threads)
    times={k:[] for k in candidates}
    for residual in [0,1]:
        ref=None
        for key,f in candidates.items():
            cp.copyto(y,seed)
            f(residual)
            out=y.get()
            if ref is None:ref=out
            assert np.isfinite(out).all() and out.tobytes()==ref.tobytes(),(key,b,name)
    a,z=cp.cuda.Event(),cp.cuda.Event()
    keys=list(candidates)
    for rnd in range(13):
        order.shuffle(keys)
        for key in keys:
            f=candidates[key]
            a.record()
            for _ in range(4):f()
            z.record()
            z.synchronize()
            if rnd>=2:times[key].append(cp.cuda.get_elapsed_time(a,z)*250)
    med={k:round(statistics.median(v),3) for k,v in times.items()}
    print(name,b,next(iter(med.values())),sorted(med.items(),key=lambda x:x[1])[:3],flush=True)
    results.append(dict(name=name,b=b,n=n,rows=rows,us=med,samples=times))

for b in (16,8,1):
    for name in ('ffn_gate','ffn_down','attn_q','attn_k'):bench(name,b)
Path('q4lab.json').write_text(json.dumps(results,indent=1))
