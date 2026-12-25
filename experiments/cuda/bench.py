"""Run with python bench.py in an isolated environment. No model or network."""
import os, sys, json, random
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
if os.name=='nt':
    base=Path(sys.prefix)/'Lib/site-packages/nvidia'
    dirs=[p for p in base.glob('*/bin')]
    handles=[os.add_dll_directory(str(p)) for p in dirs]
    os.environ['PATH']=os.pathsep.join(map(str,dirs))+os.pathsep+os.environ['PATH']
    os.environ.setdefault('CUDA_PATH',str(base/'cuda_runtime'))
import numpy as np
import cupy as cp

source=Path(__file__).with_name('prefix.cu').read_text()
kernels={g:cp.RawKernel(source,'prefix',options=(f'-DGROUP={g}',)) for g in (1,2,4,8)}
rng=np.random.default_rng(42)
order=random.Random(42)

def check(b,p):
    q=rng.normal(size=(b,24,128)).astype('f')
    k,v=rng.normal(size=(2,8,p,128)).astype('e')
    chunks=(p+511)//512
    shape=(chunks,b,24)
    out=cp.empty((*shape,128),'f')
    mz=cp.empty((*shape,2),'f')
    args=cp.asarray(q),cp.asarray(k),cp.asarray(v),out,mz,np.int32(p),np.int32(b)
    def launch(g):
        kernels[g]((b//g,8,chunks),(96*g,),args)
    ref=np.empty((*shape,128),'d')
    stats=np.empty((*shape,2),'d')
    for i in range(chunks):
        part=slice(i*512,(i+1)*512)
        for h in range(8):
            heads=slice(3*h,3*h+3)
            scores=q[:,heads].astype('d')@k[h,part].astype('d').T/np.sqrt(128)
            top=scores.max(axis=-1)
            w=np.exp(scores-top[...,None])
            ref[i,:,heads]=w@v[h,part].astype('d')
            stats[i,:,heads,0]=top
            stats[i,:,heads,1]=w.sum(axis=-1)
    groups=[g for g in kernels if b%g==0]
    samples={g:[] for g in groups}
    for g in groups:
        launch(g)
        o,s=out.get(),mz.get()
        for actual,expected in [(o,ref),(s,stats)]:
            np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=5e-5,equal_nan=False)
        if g==1:
            original=o,s
        else:
            assert np.array_equal(o,original[0]) and np.array_equal(s,original[1])
        for _ in range(5): launch(g)
    cp.cuda.Stream.null.synchronize()
    if p!=3072: return
    a,z=cp.cuda.Event(),cp.cuda.Event()
    for _ in range(31):
        order.shuffle(groups)
        for g in groups:
            a.record()
            for _ in range(5): launch(g)
            z.record()
            z.synchronize()
            samples[g].append(cp.cuda.get_elapsed_time(a,z)/5)
    print(json.dumps(dict(batch=b,prefix=p,median_ms={g:float(np.median(t)) for g,t in samples.items()},samples=samples)),flush=True)

for b in (1,8,16):
    for p in (1,7,513,3072): check(b,p)

