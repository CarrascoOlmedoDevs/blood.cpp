"""Additional differential checks on text and partial tiles. No network."""
from pathlib import Path
import subprocess as sp
import os,sys
from local_chat import Vocab

model=Path(sys.argv[1]).resolve()
v=Vocab(model)
exe=Path(__file__).resolve().parent/'build/ndcuda.exe'
def generate(ids,b,flags,steps=12,mode='split'):
    env={k:v for k,v in os.environ.items() if not k.startswith('BF_')}
    env.update({'BF_'+flag:'1' for flag in flags})
    result=sp.run([exe,model,str(b),str(steps),str(min(b,4)),mode,*map(str,ids)],
                  env=env,capture_output=True,check=True,timeout=120)
    out=[list(map(int,l.split())) for l in result.stdout.splitlines() if l.strip() and l[:1].isdigit()]
    assert len(out)==steps and all(len(row)==b for row in out)
    return out

cases=[
  (1,[1],[]),
  (1,[1]+v.encode('How do rainbows form?'),['OUTPUT']),
  (8,[1]+v.encode('Write a short example of binary search.'),['OUTPUT','PREFILL']),
  (16,[1]+v.encode('Explain why the sky appears blue during the day.'),['PREFILL','GRAPH','OUTPUT']),
  (8,[1]+[450]*62+[338],['PREFILL']),
  (16,[1]+[450]*64+[338],['PREFILL','OUTPUT']),
  (16,[1]+[450]*128+[338],['PREFILL','OUTPUT'])]
total=0
for b,ids,flags in cases:
    ref=generate(ids,b,flags)
    out=generate(ids,b,flags+['Q4'])
    assert out==ref,(b,len(ids)-1)
    total+=b*len(out)
    print('matched',b,len(ids)-1,flags,flush=True)
print(total,'greedy IDs matched')
try:
    generate([1],1,['TENSOR','Q4'])
except sp.CalledProcessError as e:
    assert e.returncode==6 and b'GGUF open failed 7' in e.stderr
else:
    raise AssertionError('Conflicting matrix layouts accepted')
