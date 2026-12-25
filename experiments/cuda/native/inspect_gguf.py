"""Read the pinned TinyLlama GGUF using the standard library."""
import struct,sys
def read(path):
    with open(path,'rb') as f:
        def number(fmt):
            return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():
            return f.read(number('Q')).decode()
        def value(t):
            if t==8:return string()
            if t==9:
                kind=number('I')
                return [value(kind) for _ in range(number('Q'))]
            return number('BbHhIif?xxQqd'[t])
        assert f.read(4)==b'GGUF' and number('I')==3
        n,m=number('Q'),number('Q')
        meta={}
        for _ in range(m):
            name=string()
            meta[name]=value(number('I'))
        tensors={}
        for _ in range(n):
            name=string()
            dims=[number('Q') for _ in range(number('I'))]
            tensors[name]=(dims,number('I'),number('Q'))
        start=(f.tell()+31)//32*32
        return meta,{k:(d,t,x+start) for k,(d,t,x) in tensors.items()}
if __name__=='__main__':
    m,w=read(sys.argv[1])
    print({k:v for k,v in m.items() if k.startswith('llama.')})
    print({k:v for k,v in w.items() if not k.startswith('blk.') or k.startswith('blk.0.')})
    print(set(t for d,t,x in w.values()))
