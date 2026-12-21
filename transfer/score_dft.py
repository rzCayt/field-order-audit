"""Retrospective sparse DFT. Validate the paired inputs, model, seed and scoring."""
from sparse_dft import runs,records,root
from score import read,validate,synthetic,statistics,json,random,sha
from collections import Counter
def summarize():
    raw=root/'sparse_dft'
    assert {q.stem for q in raw.glob('*.gz')}=={c['label'] for c in runs() if c['rate']==200}
    low={}
    checks=[866081858,705299150,445392194,666085414,324904962,610728558,281536,116422490]
    for s,h in zip((root/'low_outputs.txt').read_text().splitlines(),checks,strict=True):
        check=0
        for x in s:check=(131*check+ord(x))%1000000007
        assert h==check
        _,tag,hits,sec,seq=s.split()
        assert len(seq)==480 and seq.isdigit()
        low[tag]=(int(hits),float(sec),seq)
    assert set(low)=={c['label']for c in runs()if c['rate']==25}
    full=json.loads((root/'scores.json').read_bytes())['results']
    results={}
    for cfg in runs():
        key=cfg['label']
        if key in low:
            hits,sec,seq=low[key]
            sd=cfg['data']
            seed=cfg['seed']
            train,items=records(cfg)
            gold=''.join(str(((q['x'],q['y'])[q['i']%2]+q['op'])%10) for q in items)*2
            correct=sum(a==b for a,b in zip(seq,gold,strict=True))
            results[key]=dict(train=hits,seconds=sec,correct=correct,exact=correct,flips=sum(a!=b for a,b in zip(seq[:240],seq[240:],strict=True)),draw=sd,seed=seed,rate=25,random=full[f'S{sd}_{seed}_R0']['12']['correct'],even=full[f'S{sd}_{seed}_M0']['12']['correct'])
            continue
        r=read(raw/(key+'.gz'))
        validate(cfg,r,False)
        sd=cfg['data']
        seed=cfg['seed']
        a=f'S{sd}_{seed}_R0'
        b=f'S{sd}_{seed}_M0'
        ref=read(root/'fresh'/(a+'.gz'))
        assert r['bank']['sha']==ref['bank']['sha']
        assert all(r['env'][k]==ref['env'][k] for k in ['gpu','torch','cuda','transformers','hashes','kernels'])
        train,items=records(cfg)
        assert (train,items)==records(ref['spec'])
        # Coverage is defined on the same R0 training rows.
        obs=synthetic(cfg,r)['12']
        assert obs['gap']==full[a]['12']['gap']
        pred=[v[0] for k in ('0','2') for v in r['fields']['12'][k]['text']]
        gold=[q['value'] if 'value' in q else str(((q['x'],q['y'])[q['i']%2]+q['op'])%10)for q in items]*2
        endings=[v[2] for k in ('0','2') for v in r['fields']['12'][k]['text']]
        assert sum(x==y and z==1 for x,y,z in zip(pred,gold,endings,strict=True))==obs['exact']
        assert sum(x.strip()[:1]==y for x,y in zip(pred,gold,strict=True))==obs['correct']
        results[key]=dict(**obs,random=full[a]['12']['correct'],even=full[b]['12']['correct'],rate=cfg['rate'],draw=sd,seed=seed,seconds=r['train_seconds'],total=r['total'],peak=r['peak'])
    return results
def show(data):
    for rate in (200,25):
        group=[z for z in data.values() if z['rate']==rate]
        print('Sparse DFT rate x 1e-6',rate,'runs',len(group))
        for z in group:print(z['draw'],z['seed'], 'fit/640 random/DFT/even out of 480',z['train'],z['random'],z['correct'],z['even'])
        print('totals', {k:sum(z[k] for z in group)for k in ['train','random','correct','even','exact','flips','invalid','gap_err','other_err','first','second','foil']if k in group[0]},'full fit',sum(z['train']==640 for z in group))
        if rate==200:
            print('512 training hits',sum(z['train']==512 for z in group),'all first',sum(z['first']==480 for z in group),'all second',sum(z['second']==480 for z in group))
            for arm in ('random','even'):
                diffs=[statistics.mean((z['correct']-z[arm])/4.8 for z in group if z['draw']==sd)for sd in range(8904,8916)]
                rng=random.Random(5110)
                a=sorted(sum(rng.choices(diffs,k=12))/12 for _ in range(20000))
                print('DFT minus',arm,'points and paired draw interval',*[round(x,4)for x in [statistics.mean(diffs),a[499],a[19499]]])
        else:
            print('Default DFT on low-rate subset',sum(data[f"D200_{z['draw']}_{z['seed']}"]['correct'] for z in group))
    print('hours with checks, default-rate peak allocated GiB',round(sum(q['seconds'] for q in data.values())/3600,5),round(max(q['peak'] for q in data.values() if 'peak'in q)/2**30,3))
if __name__=='__main__':
    res=summarize()
    assert res==json.loads((root/'sparse_dft_scores.json').read_bytes())
    show(res)
