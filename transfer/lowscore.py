"""Standard-library replay. No model, network or training needed."""
from lowdesign import *
import math,statistics as st,gzip
from collections import Counter
from score import read,sha,synthetic
def evaluate():
    loc=root/'lowruns'
    gold=json.loads((root/'real/answers.json').read_bytes())
    table_gold=[int(gold[q['id']]) for q in tables()]
    assert len(table_gold)==len(gold)==96
    match_gold=[r['score']['ft']for r in fixtures()]
    old=json.loads((root/'sparse_dft_scores.json').read_bytes())
    earlier=json.loads((root/'scores.json').read_bytes())['results']
    previous={x.split()[1]:x.split()[-1]for x in (root/'low_outputs.txt').read_text().splitlines()}
    expected=[dict(label='base'),*jobs()]
    assert {c['label']for c in expected}=={p.stem for p in loc.glob('*.gz')}
    ext=root.parent/'extension'
    audit={};unit={};repeats={}
    files={n:sha(root/n)for n in ['fit.py','season.py','lowdesign.py','real/questions.json','../matches/2024-25.json','../extra/sparse_data.py']}
    env=None
    for cfg in expected:
        name=cfg['label']
        raw=read(loc/(name+'.gz'))
        if env is None:env=raw['env']
        assert raw['spec']==cfg and raw['env']==env
        assert env['model']=='Qwen2.5-7B'
        assert env['hashes']==json.loads((ext/'7B.json').read_bytes())
        assert env['files']==files and env['script']==sha(root/'lowtrain.py')
        assert env['design']==sha(root/'design.py') and env['kernels']==sha(ext/'kernels.py')
        assert raw['total']>=raw['train_seconds']>=0 and raw['peak']>0
        rec=dict(seconds=raw['train_seconds'],total=raw['total'],peak=raw['peak'])
        if name!='base':
            sd,seed=cfg['data'],cfg['seed']
            sample=read(root/'fresh'/f'S{sd}_{seed}_{cfg["arm"]}.gz')
            assert all(env[k]==sample['env'][k] for k in ('gpu','cuda','numpy','torch','transformers','hashes'))
            assert raw['bank']['sha']==sample['bank']['sha']
            train,items=records(cfg)
            assert (train,items)==records(sample['spec'])
            assert len(raw['hist'])==12 and all(len(ep['log'])==40 and all(math.isfinite(z)for vs in ep['log']for z in vs) for ep in raw['hist'])
            result=synthetic(cfg,raw)['12']
            rec.update(result)
            rec['default_correct']=(old[f'D200_{sd}_{seed}']if cfg['dft']else earlier[f'S{sd}_{seed}_{cfg["arm"]}']['12'])['correct']
            answers=raw['fields']['12']
            y=[((q['x'],q['y'])[q['i']%2]+q['op'])%10 for q in items]
            words=[v for k in ('0','2')for v in answers[k]['text']]
            assert len(words)==480
            assert sum(w[0]==str(g)and w[2]for w,g in zip(words,y*2,strict=True))==result['exact']
            key=f'D25_{sd}_{seed}'
            if cfg['dft']and key in previous:
                repeats[key]=dict(matches=sum(w[0]==q and w[2]for w,q in zip(words,previous[key],strict=True)),same_fit=rec['train']==old[key]['train'])
            assert set(raw['rewrites'])=={'3','6','7'}
            cols={'2':answers['2']['top'],**{k:[z[1]for z in a]for k,a in raw['rewrites'].items()}}
            rec['format']={k:sum(top==15+g for top,g in zip(a,y,strict=True))for k,a in cols.items()}
        else:assert not raw['bank'] and not raw['hist']
        wt=raw['external']['tables'];fb=raw['external']['games']
        assert len(wt)==192 and len(fb)==1148
        assert all(0<=d<=9 and 0<=i<152064 and (i<15 or i>24 or d==i-15) for d,i in wt+fb)
        unit[name]={}
        for task,seq,targets in [('tables',wt,table_gold),('games',fb,[v for z in match_gold for v in z])]:
            block={}
            for kind,k in [('digit',0),('top',1)]:
                z=[v[k]-15*k for v in seq]
                m=[[int(pred==g)for pred,g in zip(z[j::2],targets,strict=True)]for j in [0,1]]
                block[kind]=[sum(x)for x in m]
                block[kind+'_flip']=sum(a!=b for a,b in zip(z[::2],z[1::2]))
                if k==0:
                    unit[name][task]=m[0]if task=='tables'else [sum(m[0][i:i+2])+sum(m[1][i:i+2]) for i in range(0,len(targets),2)]
            rec[task]=block
        audit[name]=rec
    assert len(repeats)==8
    return audit,unit,repeats
def interval(a,kind):
    # a has 12 rows, each averaged over the two adapter seeds. Columns are complete test units.
    assert len(a)==12 and len(set(map(len,a)))==1
    n=len(a[0]);rng=random.Random(5110)
    samples=[]
    for _ in range(20000):
        take=rng.choices(a,k=12)
        if n==1:x=sum(q[0]for q in take)
        else:
            pooled=list(map(sum,zip(*take)))
            x=sum(rng.choices(pooled,k=n))
        samples.append(x/(12*n))
    samples.sort()
    points=[sum(map(sum,a))/(12*n),samples[499],samples[19499],samples[249],samples[19749]]
    return [round(t,4)for t in points]
def summary():
    audit,unit,repeats=evaluate()
    ret=dict(repeated=repeats,arms={},contrasts={},draws={})
    def key(arm,sd,seed):return f'{arm}_{sd}_{seed}'
    for a in ('base','R','M','D'):
        rr=[r for k,r in audit.items()if k=='base'and a=='base'or k.startswith(a+'_')]
        assert len(rr)==(1 if a=='base'else 24)
        row=dict(n=len(rr),hours=round(sum(x['seconds']for x in rr)/3600,5),elapsed=round(sum(x['total']for x in rr)/3600,5),peak=round(max(x['peak']for x in rr)/2**30,4))
        if a!='base':
            for m in ('train','correct','exact','flips','invalid','foil','default_correct','gap_err','other_err','high'):
                row[m]=sum(z[m]for z in rr)
            row['full_fit']=sum(z['train']==640 for z in rr)
            row['format']={k:sum(z['format'][k]for z in rr)for k in ('2','3','6','7')}
            ret['draws'][a]=[[audit[key(a,sd,i)]['correct']for i in (20519,20520)]for sd in range(8904,8916)]
        for m in ('games','tables'):
            row[m]={}
            for k in ('digit','top'):
                row[m][k]=[sum(z[m][k][i]for z in rr) for i in (0,1)]
                row[m][k+'_flip']=sum(z[m][k+'_flip']for z in rr)
        ret['arms'][a]=row
    for a in ('D','M'):
        for m,scale in [('field',480),('tables',1),('games',4)]:
            def vec(n):return [audit[n]['correct']]if m=='field'else unit[n][m]
            rows=[]
            for sd in range(8904,8916):
                x=[vec(key(arm,sd,i))for arm in (a,'R')for i in (20519,20520)]
                rows.append([(u+v-y-z)*50/scale for u,v,y,z in zip(*x,strict=True)])
            ret['contrasts'][a+'-R '+m]=interval(rows,m)
    ret['individual']=audit
    return ret
if __name__=='__main__':
    rec=summary()
    assert rec==json.loads((root/'lowscores.json').read_bytes())
    for name in ['arms','contrasts','draws','repeated']:print(name,rec[name])
