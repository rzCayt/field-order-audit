"""Exploratory sensitivity. Keep both seeds, arms and all calls together in a draw."""
from probes import *
def partition():
    raw=json.loads((root/'scores.json').read_bytes())['results']
    rows=[]
    for sd in range(8904,8916):
        r,m=([raw[f'S{sd}_{i}_{a}']['12'] for i in [20519,20520]] for a in ['R0','M0'])
        for x,y in zip(r,m):assert x['gap']==y['gap']
        def col(group,key):return sum(q[key]for q in group)
        n=col(r,'gap')
        rows.append((n,col(r,'gap_err')-col(m,'gap_err'),960-n,col(r,'other_err')-col(m,'other_err')))
    def stats(b):
        g,x,c,y=map(sum,zip(*b))
        if not g:return None
        return 100*x/g,100*y/c,100*(x/g-y/c),100*(x+y)/(g+c)
    rng=random.Random(5110)
    reps=[stats(rng.choices(rows,k=12))for _ in range(20000)]
    assert all(q is not None for q in reps)
    for j,key in enumerate(('gap','covered','interaction','overall')):
        sample=sorted(q[j]for q in reps)
        print(key,'effect in points and central interval',*[round(z,4) for z in (stats(rows)[j],sample[499],sample[19499])])
    print('Calls in gaps, reductions inside and outside',rows)
    print('Omitting two largest effects',stats(sorted(rows,key=lambda q:q[1]+q[3])[:-2]))
    print('By gap count',[(g,[x+y for n,x,c,y in rows if n==g*60]) for g in (0,2,4,6,8)])
def earlier():
    for arm in ('R0','M0'):
        c=Counter()
        for sub,abbr,ds in [('sparse','S',range(8900,8904)),('crossed','C',range(8902,8904))]:
            for sd in ds:
                f=read(root.parent/'extra'/sub/f'{abbr}{sd}_{arm}.gz')['field']
                c.update(test(sd,f))
        print('Earlier 1.5B same probe',arm,dict(c))
if __name__=='__main__':
    partition()
    earlier()
