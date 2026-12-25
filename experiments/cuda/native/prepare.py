"""Compile CUDA to PTX and generate a pinned tensor-offset table offline."""
from pathlib import Path
import os,sys,hashlib
import numpy as np
from inspect_gguf import read
base=Path(sys.prefix)/'Lib/site-packages/nvidia'
if os.name=='nt':
    dirs=list(base.glob('*/bin'))
    handles=[os.add_dll_directory(str(p)) for p in dirs]
    os.environ['PATH']=os.pathsep.join(map(str,dirs))+os.pathsep+os.environ['PATH']
    os.environ.setdefault('CUDA_PATH',str(base/'cuda_runtime'))
import cupy as cp
from cupy.cuda.compiler import compile_using_nvrtc
sha='da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556'
src=Path('ops.cu').read_text()+'\n'+Path('attention.cu').read_text()+'\n'+Path('grouped.cu').read_text()+'\n'+Path('tensor.cu').read_text()+'\n'+Path('output.cu').read_text()+'\n'+Path('q4lab.cu').read_text()
def prepare(path):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha: raise ValueError('Wrong GGUF')
    meta,t=read(path)
    keys='attn_norm attn_q attn_k attn_v attn_output ffn_norm ffn_gate ffn_up ffn_down'.split()
    names=['token_embd','output_norm','output']+[f'blk.{i}.{k}' for i in range(22) for k in keys]
    offsets=[t[n+'.weight'][2] for n in names]
    ptx,_=compile_using_nvrtc(src,options=('--std=c++14',),arch='75')
    if not b'.version' in ptx: raise ValueError('PTX required')
    build=Path('build')
    build.mkdir(exist_ok=True)
    (build/'weights.h').write_text('static const unsigned offset[]={'+','.join(map(str,offsets))+'};\nstatic const unsigned char expected[]={'+','.join(map(str,bytes.fromhex(sha)))+'};\nstatic const char ptx[]={'+','.join(map(str,ptx))+',0};\n')
def validate():
    rng=np.random.default_rng(814)
    kernel=cp.RawKernel(src,'attend',options=('--std=c++14',))
    count=0
    worst=0
    for b in [1,8,16]:
        for p,t in [(0,1),(0,17),(1,0),(15,3),(16,1),(17,0),(513,7),(1024,32)]:
            q=rng.normal(size=(b,32,64)).astype('f')
            kv=rng.normal(size=(p+t*b,4,2,64)).astype('e')
            ref=np.empty_like(q,dtype='d')
            for i in range(b):
                a=np.concatenate((kv[:p],kv[p+i::b])).astype('d')
                for h in range(4):
                    sl=slice(h*8,h*8+8)
                    score=q[i,sl]@a[:,h,0].T/8
                    w=np.exp(score-score.max(axis=1,keepdims=True))
                    ref[i,sl]=(w@a[:,h,1])/w.sum(axis=1,keepdims=True)
            out=cp.empty_like(cp.asarray(q))
            for g in ([1] if b==1 else [1,2,4]):
                kernel((b//g,4),(256*g,),(cp.asarray(q),cp.asarray(kv),out,*map(np.int32,(p,t,b,0)),cp.full(b+1,t,dtype=cp.int32)))
                y=out.get()
                np.testing.assert_allclose(y,ref,rtol=2e-5,atol=5e-6,equal_nan=False)
                worst=max(worst,float(abs(y-ref).max()))
                count+=1
    print('attention cases:',count,'max absolute error:',worst)
if __name__=='__main__':
    prepare(sys.argv[1])
    validate()
