"""Only microbenchmarks. Quantization cost included, layout conversion excluded."""
from prepare import cp,np,Path,read,sha,hashlib
import sys,random,json,statistics
model=Path(sys.argv[1])
with model.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError('wrong model')
_,tensors=read(model)
module=cp.RawModule(code='\n'.join(Path(k+'.cu').read_text() for k in ['ops','q4lab','grouped','probe_dp4a']),options=('--std=c++14',))
fn=module.get_function
rng=np.random.default_rng(42)
order=random.Random(310)
results=[]
def bench(name,b):
    (n,rows),kind,off=tensors['blk.0.'+name+'.weight']
    assert kind==2
    k=n//32
    raw=np.fromfile(model,dtype='u1',count=k*rows*18,offset=off)
    w=cp.asarray(raw)
    packed=cp.empty_like(w)
    wp=cp.empty(5*k*rows,'u4')
    xp=cp.empty(9*k*b,'u4')
    fn('interleave')((rows*n//8//256,),(256,),(w,packed,np.int32(n)))
    fn('planar')((rows*k//256,),(256,),(w,wp,np.int32(k*rows)))
    a=rng.normal(size=(b,n)).astype('f')
    a[0,:32]=0
    x=cp.asarray(a)
    y=cp.empty((b,rows),'f')
    keys=['exact']+[f'dp{t}' for t in (1,4,8,16) if t<=b]
    funcs={key:fn(key) for key in keys[1:]+['quant','p8x16','p4x8','p8x1','d2x8','mm']}
    def launch(key):
        if key=='exact':
            f,r,th=('p8x16',8,128) if b==16 else ('p4x8',4,64) if b==8 else ('p8x1',8,64)
            if rows==256:f,r,th=('d2x8',2,128) if b>1 else ('mm',1,256)
            funcs[f]((rows//(r*th//32),2 if rows==256 and b==16 else 1),(th,),(w if rows==256 else packed,x,y,np.int32(n),np.int32(rows),np.int32(0)))
        else:
            funcs['quant']((b*k//8,),(256,),(x,xp,np.int32(b*k)))
            funcs[key]((rows//4,b//int(key[2:])),(128,),(wp,xp,y,np.int32(k),np.int32(rows),np.int32(b)))
    launch('exact')
    exact=y.get()
    # Independent NumPy reference for quantization, unpacking and int8 dots.
    vals=a.reshape(b,k,32)
    scale=np.abs(vals).max(2)/np.float32(127)
    z=np.rint(vals/np.where(scale==0,1,scale)[:,:,None]).astype('i4')
    blk=raw.reshape(rows,k,18)
    d=blk[:,:,:2].copy().view('e').reshape(rows,k).astype('d')
    u=blk[:,:,2:]
    v=np.concatenate([u&15,u>>4],axis=2).astype('i4')-8
    take=np.arange(0,rows,max(1,rows//64))
    want=(np.einsum('bki,rki->brk',z,v[take])*d[take]*scale[:,None,:]).sum(2)
    for key in keys[1:]:
        launch(key)
        out=y.get()
        np.testing.assert_allclose(out[:,take],want,atol=.0002,rtol=.0001)
    err=float(np.linalg.norm(out-exact)/np.linalg.norm(exact))
    times={key:[] for key in keys}
    start,end=cp.cuda.Event(),cp.cuda.Event()
    for r in range(17):
        order.shuffle(keys)
        for key in keys:
            start.record()
            for _ in range(5):launch(key)
            end.record()
            end.synchronize()
            if r>=2:times[key].append(cp.cuda.get_elapsed_time(start,end)*200)
    med={key:round(statistics.median(t),2) for key,t in times.items()}
    print(name,b,med,round(err*100,3),flush=True)
    results.append(dict(name=name,b=b,rel_l2=err,us=med,samples=times))

for b in (16,8,1):
    for name in ('ffn_gate','ffn_down','attn_q','attn_k'):bench(name,b)
Path('dp4a.json').write_text(json.dumps(results,indent=1))
