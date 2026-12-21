"""Post hoc. Freeze training rows missed by both DFT rates after epoch 2."""
from score import read, root
from lowdesign import jobs, records
import math, statistics
def main():
    cells=[]
    old=read(root/'lowruns/base.gz')
    assert old['spec']==dict(label='base')
    scores=__import__('json').loads((root/'lowscores.json').read_bytes())
    for c in jobs():
        if not c['dft']:continue
        sd,seed=c['data'],c['seed']
        lo=read(root/'lowruns'/(c['label']+'.gz'))
        hi=read(root/'sparse_dft'/f'D200_{sd}_{seed}.gz')
        assert lo['bank']['sha']==hi['bank']['sha']
        train,test=records(c)
        assert (train,test)==records(hi['spec'])
        for i,x in enumerate(train):
            y=int(x['value'])
            def track(data):
                return [(int(p==y),math.exp(lp)) for p,lp,top in [data['hist'][ep-1]['gold'][i] for ep in (2,6,12)]]
            a,b=track(hi),track(lo)
            if a[0][0]==b[0][0]==0:cells.append((sd,seed,a,b))
        orig=root/'restored'/f'D25_{sd}_{seed}.gz'
        if orig.exists():
            first=read(orig)
            assert first['hist'][-1]['hash']==lo['hist'][-1]['hash']
            assert first['fields']['12']==lo['fields']['12']
    print('DFT shared misses at epoch 2',len(cells),'draw-seed pairs',len(set(c[:2] for c in cells)))
    for k in [2,3]:
        print('Rate',200 if k==2 else 25,'epochs 2,6,12: (hits, mean gold prob)',[(sum(c[k][j][0]for c in cells),round(statistics.mean(c[k][j][1]for c in cells),6)) for j in range(3)])
    for ids in (list(range(8904,8916)),[i for i in range(8904,8916)if i not in (8905,8908,8911,8915)]):
        print('Draws',ids)
        for arm in 'RMD':
            seq=[scores['draws'][arm][i-8904] for i in ids]
            print(arm,'hits A,B',list(map(sum,zip(*seq))))
if __name__=='__main__':main()
