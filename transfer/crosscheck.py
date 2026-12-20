"""Independent endpoint counts derived directly from decoded responses."""
import json,gzip,statistics,itertools,random
from pathlib import Path
from future import panels,jobs,make,sports
from rates import controls
from next36data import names
root=Path(__file__).resolve().parent
def run(report):
    for sd in range(8900,8916):
        assert len(set(names(sd)))==8
    effects={}
    saves=[]
    for d,configs in [('raw',jobs()),('fresh',panels()),('paired',controls())]:
        for c in configs:
            label=c['label']
            raw=json.loads(gzip.decompress((root/d/(label+'.gz')).read_bytes()))
            truth=[]
            for _ in range(2):
                for group in range(4):
                    for i in range(10):
                        j=(i+5)%10
                        for x,y in ((i,j),((i+2)%10,j),(i,(j+2)%10)):
                            truth.append(str(((y if group%2 else x)+int(group<2))%10))
            for ep,f in raw['fields'].items():
                expected=report['results'][label][ep]
                a,b=f['0']['text'],f['2']['text']
                def first(z):
                    s=z[0].strip()
                    return s[0] if s and s[0].isascii() and s[0].isdigit() else '?'
                n=sum(first(z)==y for z,y in zip(a+b,truth*2,strict=True))
                assert n==expected['correct']
                assert sum(z[0]==y and z[2]==1 for z,y in zip(a+b,truth*2,strict=True))==expected['exact']
                assert sum(first(u)!=first(v)for u,v in zip(a,b,strict=True))==expected['flips']
                if d=='fresh':
                    effects.setdefault(c['data'],[]).append(n if c['arm']=='M0' else -n)
                    saves.append((c['arm'],raw['train_seconds'],raw['peak']))
    a=[sum(v)/2 for v in effects.values()]
    assert a==report['prospective']['differences'] and len(a)==12
    print('Fresh gain in points by draw', [round(n/4.8,3)for n in a])
    for seed in (20519,20520):
        vals=[q[5]/4.8 for q in report['prospective']['pairs'] if q[1]==seed]
        print('Mean and sample SD by initialization',seed,round(statistics.mean(vals),3),round(statistics.stdev(vals),3))
    for rate in (50,25):
        for seed in (20519,20520):
            x,y=[report['results'][f'{a}{rate}_{seed}']['12'] for a in ('R','D')]
            print('SFT vs DFT at rate x 1e-6',rate,seed,'fit',x['train'],y['train'],'correct',x['correct'],y['correct'],'both fully fitted',x['train']==y['train']==640)
    loo=[(sum(a)-v)/11/4.8 for v in a]
    print('Leave-one-draw-out range',round(min(loo),4),round(max(loo),4))
    for arm in ('R0','M0'):
        seconds=statistics.mean(z[1] for z in saves if z[0]==arm)
        print(arm,'mean fit seconds',round(seconds,2),'GiB',round(max(z[2]for z in saves if z[0]==arm)/2**30,3))
        if arm=='M0' and sum(a)>0:print('Even fit GPU hours per mean point',round(seconds/3600/(statistics.mean(a)/4.8),6))
    games=json.loads((root.parent/'matches/2023-24.json').read_bytes())['matches']
    for spec in sports():
        name=spec['label']
        data=json.loads(gzip.decompress((root/'fresh'/(name+'.gz')).read_bytes()))['fields']['held']['text']
        counts={'ties':0,'decisive':0}
        for j,match in enumerate(games):
            x,y=match['score']['ft']
            side='ties' if x==y else 'decisive'
            for i,z in enumerate(data[j*8:j*8+8]):
                counts[side]+=int(z[0]==str(x if i<4 else y) and z[2])
        for side,n in counts.items():assert n==report['results'][name][side]['exact']
    print('All field and match endpoints verified from decoded text.')
if __name__=='__main__':run(json.loads((root/'scores.json').read_bytes()))
