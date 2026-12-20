"""Exploratory format sensitivity. Never execute generated Python.
Match on (task, seed, sample index), and report the intersection separately.
An extracted return is the first standalone line starting with 'return '.
No candidate search after that line, syntax repair or edits to the expression.
"""
import gzip,json,sys,random,statistics
from pathlib import Path
from collections import Counter,defaultdict
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'evaluation'))
from grade import accepted,keys
def extract(text):
    return next((s.strip()for s in text.splitlines()if s.strip().startswith('return ')),'')
def data(folder,method,seed):
    e=json.loads(gzip.decompress((root/folder/(str(seed)+'_'+method+'.gz')).read_bytes()))
    assert e['code']['ids']==keys and len(e['code']['samples'])==256
    return [a[0]for a in e['code']['samples']]
def audit(folder):
    pairs={}
    original=json.loads((root/'evaluation'/(folder+'.json')).read_bytes())
    for seed in [20519,20520]:
        x=data(folder,'D0',seed)
        y=data(folder,'R0',seed)
        for i,(a,b) in enumerate(zip(x,y)):
            pairs[(keys[i//8],seed,i%8)]=(a,b)
    for mode in ['strict','first_return']:
        stats=Counter()
        byproblem=defaultdict(Counter)
        for (key,seed,j),responses in pairs.items():
            (u,p),(v,q)=[accepted(key,text if mode=='strict' else extract(text)) for text in responses]
            assert p<=u and q<=v
            stats.update(dict(d_evaluable=int(u),s_evaluable=int(v),d_pass=int(p),s_pass=int(q),common=int(u and v),
                              d_common=int(p and v),s_common=int(q and u),only_d=int(p and v and not q),only_s=int(q and u and not p)))
            byproblem[key].update(dict(c=int(u and v),diff=int(p and v)-int(q and u)))
        if mode=='strict':
            for label,arm in [('d','D0'),('s','R0')]:
                for kind,abbr in [('evaluable','valid'),('pass','p1')]:
                    assert stats[label+'_'+kind]==sum(r['code']['all'][abbr]for r in original if r['name'].endswith(arm))
        r=random.Random(5110);draws=[]
        for _ in range(20000):
            block=r.choices(keys,k=len(keys))
            count=sum(byproblem[k]['c']for k in block)
            if count:draws.append(100*sum(byproblem[k]['diff']for k in block)/count)
        draws.sort()
        print(folder,mode,dict(stats),'matched tasks',sum(v['c']>0 for v in byproblem.values()),
              'paired pp and central 95%',round(100*(stats['d_common']-stats['s_common'])/stats['common'],3),
              round(draws[499],3),round(draws[19499],3))
if __name__=='__main__':
    for folder in ['local15','cloud7']:audit(folder)
