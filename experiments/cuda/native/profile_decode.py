"""Instrument a disposable copy. Run from native with the build venv and GGUF path."""
import os,sys,shutil,tempfile,subprocess as sp,statistics,json
from pathlib import Path
src=Path('bridge.c').read_text()
assert 'cuEventElapsedTime' not in src
src=src.replace('#define RUN(','''static CUevent beg[320],fin[320];
static int calls;
static const char *names[320];
#define RUN(''').replace('CHECK(cuLaunchKernel(f,','if(step>4){names[calls]=#f;CHECK(cuEventRecord(beg[calls],stream));} CHECK(cuLaunchKernel(f,').replace('stream,args,0)); }','stream,args,0)); if(step>4){CHECK(cuEventRecord(fin[calls],stream));calls++;} }')
src=src.replace('CHECK(cuModuleLoadData','for(int i=0;i<320;i++){CHECK(cuEventCreate(&beg[i],0));CHECK(cuEventCreate(&fin[i],0));} CHECK(cuModuleLoadData')
src=src.replace('int nd_best(int i){','''int nd_best(int i){
    if(i==0 && calls){
        for(int j=0;j<calls;j++){
            float ms; CHECK(cuEventElapsedTime(&ms,beg[j],fin[j]));
            fprintf(stderr,"%d %s %.6f\\n",step,names[j],ms);
        }
        calls=0;
    }''')
model=Path(sys.argv[1]).resolve()
env={k:v for k,v in os.environ.items() if not k.startswith('BF_')}
env.update(BF_Q4='1',BF_PREFILL='1',BF_OUTPUT='1')
with tempfile.TemporaryDirectory() as td:
    d=Path(td)
    for p in Path('.').glob('*'):
        if p.suffix in ('.blood','.cu','.py','.ps1'):shutil.copy(p,d)
    shutil.copytree('src',d/'src')
    (d/'bridge.c').write_text(src)
    sp.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File','build.ps1','-Model',model,'-Venv',sys.prefix],cwd=d,env=env,check=True)
    results=[]
    for b,p in [(16,5),(16,512),(8,5),(1,5)]:
        ids=([1]+[450,7483,310,3444,338,3681,29889,13]*64)[:p]+[338]
        cmd=[d/'build/ndcuda.exe',model,str(b),'36',str(min(4,b)),'split',*map(str,ids)]
        out=sp.run(cmd,capture_output=True,env=env,check=True,timeout=120)
        times={}
        for line in out.stderr.decode().splitlines():
            step,name,ms=line.split()
            times[name]=times.get(name,0)+float(ms)/32
        assert len(out.stderr.splitlines())==268*32
        wall=float(out.stdout.decode().split('elapsed_ms ')[1])/32
        print(b,p,round(wall,3),{k:round(v,3) for k,v in times.items()},flush=True)
        results.append(dict(b=b,p=p,wall_ms=wall,kernel_ms=times))
    Path('post_q4.json').write_text(json.dumps(results,indent=2))
