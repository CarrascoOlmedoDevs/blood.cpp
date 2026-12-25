"""Check paired trials before reporting throughput and token agreement."""
from pathlib import Path
import json,statistics
rows=json.loads(Path(__file__).with_name('decode.json').read_text())
assert len(rows)==40
for b in (1,8,16):
    decoded={}
    for engine in (['llama','reuse'] if b==1 else ['llama','base','reuse']):
        data=[r for r in rows if r['b']==b and r['mode']==engine]
        assert sorted(x['round'] for x in data)==list(range(5))
        assert all(x['ids']==data[0]['ids'] for x in data)
        decoded[engine]=data[0]['ids']
        rates=[x['tps'] for x in data]
        print(b,engine,'median %.2f min %.2f max %.2f'%(statistics.median(rates),min(rates),max(rates)))
    if b>1:assert decoded['base']==decoded['reuse']
    matched=[sum(i==j for i,j in zip(u,v)) for u,v in zip(decoded['llama'],decoded['reuse'])]
    print('first-step matches',matched[0],'/',b,'all positions',sum(matched),'/',20*b)
