"""Retrospective analysis by the number of informative examples in random placement."""
from score import root, read, records, inputs, digit
from lowdesign import jobs
from collections import Counter
from statistics import mean
import json,random
from itertools import combinations
def main():
    summaries=json.loads((root/'lowscores.json').read_bytes())
    runs=json.loads((root/'scores.json').read_bytes())['prospective']['pairs']
    means=[(x[5]+y[5])/9.6 for x,y in zip(runs[::2],runs[1::2])]
    leave=[mean(z)for z in combinations(means,10)]
    print('All leave-two-out estimates',len(leave),round(min(leave),4),round(max(leave),4))
    for rate in (200,25):
        cp={sd:Counter()for sd in range(8904,8916)}
        for a in 'RMD':
            ent=[];length=[];table=[]
            for cfg in jobs():
                if cfg['label'][0]!=a:continue
                sd,i=cfg['data'],cfg['seed']
                p=(root/'lowruns'/(cfg['label']+'.gz')if rate==25 else
                   root/'fresh'/f'S{sd}_{i}_{a}0.gz' if a!='D' else root/'sparse_dft'/f'D200_{sd}_{i}.gz')
                raw=read(p)
                assert raw['spec']['rate']==rate
                hist=raw['hist'][11]
                ent.extend(x[1] for x in hist['log'])
                length.extend(n-end for _,n,end in hist['length_probe'])
                if rate==25:
                    table.append(tuple(z[0]for z in raw['external']['tables'][60:62]))
                if a=='D':continue
                data=inputs(sd)
                nums=[Counter((v['tag'],v['swap'])for v in data[key] if v['cross']and v['x']!=v['y'])for key in ('R0','M0')]
                items=records(cfg)[1]
                for j in (0,1):
                    for q,(w,n,end) in zip(items,raw['fields']['12'][str(j*2)]['text'],strict=True):
                        y=((q['x'],q['y'])[q['i']%2]+q['op'])%10
                        b=nums[0][q['tag'],j]
                        assert b in (0,1,2) and nums[1][q['tag'],j]==1
                        cp[sd][a,b,'n']+=1
                        cp[sd][a,b,'e']+=int(digit(w)!=y)
                        if b==1:
                            same=all(v['swap']==u['swap'] for v,u in zip(data['R0'],data['M0']) if v['tag']==q['tag'] and v['cross'] and v['x']!=v['y'])
                            cp[sd][a,str(same),'n']+=1
                            cp[sd][a,str(same),'e']+=int(digit(w)!=y)
            assert len(ent)==960 and len(length)==768
            print(rate,a,'epoch 12 entropy and length',round(mean(ent),9),round(mean(length),5))
            if a=='M' and rate==25:
                assert table==[(5,3)]*24
                assert json.loads((root/'real/questions.json').read_bytes())[30]['id']=='nu-956'
                print('nu-956 original to reversed',table[0],len(table))
        for b in (0,1,2,'True','False'):
            pairs=[(x['R',b,'n'],x['R',b,'e'],x['M',b,'e']) for x in cp.values()]
            assert all(x['M',b,'n']==x['R',b,'n']for x in cp.values())
            def gain(v):
                n,r,m=map(sum,zip(*v))
                return (r-m)*100/n
            rng=random.Random(5110)
            if type(b)==str:
                print(rate,'one example, same assignment?',b,'calls,R errors,M errors',list(map(sum,zip(*pairs))))
                continue
            sim=sorted(gain(rng.choices(pairs,k=12)) for _ in range(20000))
            print(rate,b,'calls,R errors,M errors',list(map(sum,zip(*pairs))),'pp',*[round(t,3)for t in (gain(pairs),sim[499],sim[19499])])
    ix=summaries['individual']
    paired=[(r,ix['M'+k[1:]])for k,r in ix.items()if k.startswith('R') and r['train']==ix['M'+k[1:]]['train']==640]
    print('Fully fitted low-rate SFT pairs, extra covered errors',len(paired),sum(m['other_err']-r['other_err']for r,m in paired))
if __name__=='__main__':main()
