"""Additional projection, graph replay and causal masking checks."""
from bloodflow import run
from prepare import cp,np,src

def tensor_check():
    rng=np.random.default_rng(625)
    f=cp.RawKernel(src,'tensor',options=('--std=c++14',))
    worst=0
    for b,n in ((8,2048),(16,5632),(64,2048)):
        rows=128
        block=rng.integers(0,256,(rows,n//32,18),dtype='u1')
        d=rng.uniform(-.04,.04,(rows,n//32)).astype('e')
        block[:,:,:2]=d.view('u1').reshape(rows,-1,2)
        packed=block[:,:,2:]
        values=np.concatenate((packed&15,packed>>4),axis=2).astype('f')-8
        w=(values*d[:,:,None]).astype('e').reshape(rows,n)
        x=rng.normal(size=(b,n)).astype('f')
        for add in [0,1]:
            residual=rng.normal(size=(b,rows)).astype('f')
            out=cp.asarray(residual)
            f((rows//16,b//8),(128,),(cp.asarray(block),cp.asarray(x),out,*map(np.int32,(n,rows,add))))
            expected=x.astype('e').astype('d')@w.astype('d').T+add*residual
            y=out.get()
            np.testing.assert_allclose(y,expected,atol=.001,rtol=.0002,equal_nan=False)
            worst=max(worst,float(abs(y-expected).max()))
    print('6 MMA projections passed, worst abs error',worst,flush=True)

def output_check():
    f=cp.RawKernel(src,'greedy',options=('--std=c++14',))
    y=np.zeros((16,32000),'f')
    y[0,31999]=1
    y[1,31]=y[1,128]=3
    y[2,256]=y[2,3]=4
    y[3:6,200]=[np.nan,np.inf,-np.inf]
    y[6:]=np.random.default_rng(625).normal(size=(10,32000))
    expected=y.argmax(axis=1)
    expected[3:6]=-1
    ids=cp.empty(16,dtype=cp.int32)
    f((16,),(256,),(cp.asarray(y),ids))
    np.testing.assert_array_equal(ids.get(),expected)
    print("16 greedy vectors passed",flush=True)

if __name__=='__main__':
    output_check()
    tensor_check()
    for b,p in [(1,0),(8,1),(16,7),(8,8),(1,63),(16,64),(8,65),(16,129)]:
        ref=run(b,p,12,'base')[1]
        for v in ['GRAPH','PREFILL','PREFILL+GRAPH+OUTPUT']:
            assert run(b,p,12,v)[1]==ref,(b,p,v)
        print('matched',b,p,flush=True)
