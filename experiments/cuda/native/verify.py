"""Validate the executable against independent agent runs and the local client."""
from compare import run,root,model,bin_dir,prompt
from local_chat import Vocab
import subprocess as sp,sys,ast,json
v=Vocab(model)
for text in ['The capital of France is','Hello world!','\u00bfC\u00f3mo est\u00e1s?','Blood + CUDA = 42','<|assistant|>\n']:
    ref=sp.run([bin_dir/'llama-tokenize.exe','-m',model,'-p',text,'--ids'],capture_output=True,check=True)
    ids=ast.literal_eval(ref.stdout.decode().strip())
    assert [1]+v.encode(text)==ids,(text,v.encode(text),ids)
print('5 tokenizer cases passed',flush=True)
rows=json.loads((root/'decode.json').read_text())
batch=next(r['ids'] for r in rows if r['b']==16 and r['mode']=='reuse')
for i in range(16):
    single=run('reuse',1,prompt[:-1]+[prompt[-1]+i],20)
    assert [step[0] for step in single['ids']]==[step[i] for step in batch],i
print('16 isolated histories matched 320/320 IDs',flush=True)
if len(sys.argv)>3:
    with sp.Popen([sys.executable,'local_chat.py',model],cwd=root,stdout=sp.PIPE) as server:
        try:
            assert b'Ready' in server.stdout.readline()
            req=sp.run([sys.argv[3],'ask','lmstudio','ndcuda'],input=b'What is the capital of France?',capture_output=True,timeout=90,check=True)
            print(req.stdout.decode())
            assert req.stdout.strip()
            assert server.wait(timeout=10)==0
        finally:
            if server.poll() is None:server.terminate()
