"""Post hoc two-call probes. The flag never inspects an absolute target digit."""
from design import *
from collections import Counter
import random,json,gzip,statistics
def read(path):return json.loads(gzip.decompress(path.read_bytes()))
def test(sd,f):
    items=[q for q in ev(sd) if q['new']]
    c=Counter()
    for i in range(0,240,3):
        q=items[i]
        role=q['i']%2
        gold=((q['x'],q['y'])[role]+q['op'])%10
        assert q['x']!=q['y']
        for order in ['0','2']:
            def get(k,n):
                text,_,end=f[k]['text'][n]
                assert end and text in list('0123456789')
                return int(text)
            base=get(order,i)
            swap=get('2' if order=='0' else '0',i)
            idx=i+2-role
            before=(q['x'],q['y'])
            after=(items[idx]['x'],items[idx]['y'])
            assert after[role]==before[role] and (after[1-role]-before[1-role])%10==2
            edit=get(order,idx)
            # Two checks share the original call. A flag needs only a changed answer.
            flags={'swap':base!=swap,'edit':base!=edit}
            assert base in (gold,(before[1-role]+q['op'])%10)
            assert edit in (gold,(after[1-role]+q['op'])%10)
            c['n']+=1
            c['wrong']+=base!=gold
            for name,flag in flags.items():
                if flag:c[name+('_tp' if base!=gold else '_fp')]+=1
    assert c['n']==160 and c['wrong']==c['edit_tp']
    return c
def main():
    for arm in ('R0','M0'):
        for start,end,folder in [(8900,8904,'raw'),(8904,8916,'fresh')]:
            c=Counter()
            for sd in range(start,end):
                for seed in (20519,20520):
                    f=read(root/folder/f'S{sd}_{seed}_{arm}.gz')['fields']['12']
                    c.update(test(sd,f))
            print('Original call detection',start,end-1,arm,dict(c))
    for folder in ('local15','cloud7'):
        data=json.loads((root.parent/'evaluation'/(folder+'.json')).read_bytes())
        d={r['name']:r['by_task']for r in data}
        keys=sorted(d['base'])
        for arm in ('M0','D0'):
            for k in (1,8):
                def score(key,method):
                    counts=[d[f'{seed}_{method}'][key][1] for seed in (20519,20520)]
                    return sum(counts)/16 if k==1 else sum(n>0 for n in counts)/2
                dx=[score(key,arm)-score(key,'R0') for key in keys]
                assert len(dx)==32
                rng=random.Random(5110)
                a=sorted(100*sum(rng.choices(dx,k=32))/32 for _ in range(20000))
                print(folder,arm,'vs R0 pass',k,'mean, central 95% in points',*[round(x,4)for x in (100*statistics.mean(dx),a[499],a[19499])])
    rows=json.loads((root/'scores.json').read_bytes())['prospective']
    v=rows['differences']
    print('Paired draw gains, median and largest two share',statistics.median(v),round(sum(sorted(v)[-2:])/sum(v),5))
    for name in ['gap_err','other_err']:
        per=[]
        for sd in range(8904,8916):
            def value(a):return sum(raw[f'S{sd}_{seed}_{a}']['12'][name] for seed in (20519,20520))
            per.append(value('R0')-value('M0'))
        print('Errors saved by draw',name,per,sum(per))
if __name__=='__main__':
    raw=json.loads((root/'scores.json').read_bytes())['results']
    main()
