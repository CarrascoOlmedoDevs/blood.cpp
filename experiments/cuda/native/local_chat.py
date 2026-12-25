"""Optional single-request loopback adapter for the native token-ID executable."""
from http.server import BaseHTTPRequestHandler,HTTPServer
import json,sys,subprocess,hashlib,os
from pathlib import Path
from inspect_gguf import read

class Vocab:
    def __init__(self,path):
        with open(path,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!='da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556':
                raise ValueError('Wrong GGUF')
        data,_=read(path)
        self.tokens=data['tokenizer.ggml.tokens']
        self.ids={s:i for i,s in enumerate(self.tokens) if i>=259}
        self.scores=data['tokenizer.ggml.scores']

    def encode(self,text):
        # SentencePiece merge priority: highest score, leftmost on ties.
        pieces=list((' '+text).replace(' ','\u2581'))
        while True:
            best=-float('inf')
            at=None
            for i in range(len(pieces)-1):
                key=self.ids.get(pieces[i]+pieces[i+1])
                if key is not None and self.scores[key]>best:
                    best=self.scores[key]
                    at=i
            if at is None:break
            pieces[at:at+2]=[pieces[at]+pieces[at+1]]
        ids=[]
        for piece in pieces:
            if piece in self.ids:ids.append(self.ids[piece])
            else:ids.extend(x+3 for x in piece.encode())
        return ids

    def decode(self,ids):
        out=bytearray()
        for i in ids:
            if i==2:break
            if 3<=i<259:out.append(i-3)
            elif i>=259:out.extend(self.tokens[i].replace('\u2581',' ').encode())
        return out.decode(errors='replace').strip()

def answer(messages,n):
    if not isinstance(messages,list) or not 1<=len(messages)<=16:raise ValueError
    ids=[1]
    for m in messages:
        role=m['role']
        content=m['content']
        if role not in ('user','assistant','system') or not isinstance(content,str) or len(content)>4096:
            raise ValueError
        ids.extend(vocab.encode('<|'+role+'|>\n'+content))
        ids.append(2)
    ids.extend(vocab.encode('<|assistant|>\n'))
    if len(ids)>1024 or not 1<=n<=128:raise ValueError
    args=[Path(__file__).resolve().parent/'build/ndcuda.exe',model,'1',str(n),'1','same',*map(str,ids)]
    r=subprocess.run(args,capture_output=True,timeout=70,check=True)
    words=[int(s) for s in r.stdout.splitlines() if s.strip().isdigit()]
    if len(words)!=n:raise RuntimeError
    return vocab.decode(words)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        if self.path!='/v1/chat/completions' or self.headers.get('Host')!='127.0.0.1:1234' or 'Origin' in self.headers:
            return self.send_error(403)
        if self.headers.get_content_type()!='application/json':return self.send_error(415)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=32768:raise ValueError
            req=json.loads(self.rfile.read(n))
            if req['model']!='ndcuda':raise ValueError
            text=answer(req['messages'],int(req.get('max_tokens',48)))
        except (KeyError,ValueError,TypeError):return self.send_error(400)
        except (RuntimeError,subprocess.SubprocessError,OSError):return self.send_error(503)
        if req.get('stream'):
            payload='data: '+json.dumps({'choices':[{'delta':{'content':text},'finish_reason':None}]})+'\n\ndata: [DONE]\n\n'
            mime='text/event-stream'
        else:
            payload=json.dumps({'choices':[{'message':{'role':'assistant','content':text}}]})
            mime='application/json'
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload.encode())

if __name__=='__main__':
    model=Path(sys.argv[1]).resolve()
    vocab=Vocab(model)
    with HTTPServer(('127.0.0.1',1234),Handler) as server:
        server.timeout=60
        print('Ready for one local request',flush=True)
        server.handle_request()
