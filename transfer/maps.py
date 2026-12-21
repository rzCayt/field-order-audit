"""Check which selector each draw actually uses. Cluster sensitivity is exploratory."""
from probes import *
from collections import defaultdict
from next36data import names
def run():
    out=defaultdict(list)
    count=Counter()
    for sd in range(8904,8916):
        e=[q for q in ev(sd) if q['new']]
        fields={q['tag']:q['i']%2 for q in e}
        key=''.join(sorted(n for n,s in fields.items() if s==0))
        assert key==''.join(sorted(names(sd)[::2]))
        scores=Counter()
        for a in ['R0','M0']:
            for row in inputs(sd)[a]:
                assert ((row['x'],row['y'])[fields[row['tag']]]+row['op'])%10==int(row['value'])
            for seed in (20519,20520):
                f=read(root/'fresh'/f'S{sd}_{seed}_{a}.gz')['fields']['12']
                for side in ('0','2'):
                    for i,q in enumerate(e):
                        truth=((q['x'],q['y'])[fields[q['tag']]]+q['op'])%10
                        hit=int(f[side]['text'][i][0]==str(truth))
                        count[a,q['op']]+=hit
                        scores[a]+=hit
        delta=(scores['M0']-scores['R0'])/9.6
        out[key].append(delta)
        print('Draw',sd,'X names',key,'change in points',round(delta,4))
    assert len(out)==11
    print('Correct per 5760 by arm and operation',dict(count))
    a=[statistics.mean(v)for v in out.values()]
    rng=random.Random(5110)
    z=sorted(sum(rng.choices(a,k=len(a)))/len(a)for _ in range(20000))
    print('Equal weight per distinct assignment (exploratory)',*[round(x,4)for x in (statistics.mean(a),z[499],z[19499])])
if __name__=='__main__':run()
