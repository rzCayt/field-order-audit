"""Recompute the 7B follow-ups without ML dependencies. Python 3.12 or 3.13."""
import math,statistics,random,hashlib,gzip,json
from collections import Counter
from future import *
from rates import controls
def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digit(s):
    c=s.lstrip()[:1]
    return int(c) if c and c in '0123456789' else -1
def validate(cfg,raw,new):
    env=raw['env']
    assert cfg==raw['spec'] and env['model']=='Qwen2.5-7B'
    ext=root.parent/'extension'
    assert env['hashes']==json.loads((ext/'7B.json').read_bytes())
    assert env['kernels']==sha(ext/'kernels.py') and env['design']==sha(root/'design.py')
    assert env['script']==sha(root/('prospective.py' if new else 'fit.py'))
    if new:assert env['files']=={n:sha(root/n)for n in ['fit.py','future.py','season.py']}
    assert len(raw['hist'])==cfg.get('epochs',0)
    assert all(len(h['log'])==40 and all(math.isfinite(i)for v in h['log'] for i in v) for h in raw['hist'])
    assert raw['peak']>0 and raw['total']>=raw['train_seconds']>=0
    if 'seed' in cfg:
        old=read(root.parent/'cloud7'/(str(cfg['seed'])+'_D0.gz'))
        assert old['bank']['sha']==raw['bank']['sha']
def hitprob(hist,train):
    for h in hist:
        if 'hits' not in h:continue
        correct=[];missed=[]
        assert len(h['gold'])==len(train)==640
        for row,(pred,lp,top) in zip(train,h['gold']):
            assert math.isfinite(lp) and lp<=0
            (correct if pred==int(row['value']) else missed).append(math.exp(lp))
        assert len(correct)==h['hits']
    return dict(train=len(correct),p_hit=round(statistics.mean(correct),8),p_miss=round(statistics.mean(missed),12) if missed else None)
def synthetic(cfg,raw):
    b,items=records(cfg)
    info=Counter((v['tag'],v['swap'])for v in (check36(8899) if cfg['data']==8899 else inputs(cfg['data']))['R0'] if v['cross'] and v['x']!=v['y'])
    out={}
    assert sorted(map(int,raw['fields']))==list(range(12,cfg['epochs']+1,12))
    for ep,fields in raw['fields'].items():
        fit=hitprob(raw['hist'][:int(ep)],b)
        if cfg['data']==8899 and cfg['dft'] and cfg['rate']==200 and ep=='12':
            old=read(root.parent/'cloud7'/(str(cfg['seed'])+'_D0.gz'))
            fit['same_hash']=raw['hist'][11]['hash']==old['hist'][11]['hash']
        assert set(fields)=={'0','2'}
        for z in fields.values():assert all(len(z[k])==240 for k in ('text','arg','top','lp'))
        correct=exact=flips=full_flips=high=gap=gap_err=foil=second=first=invalid=other_err=both_wrong=0
        for i,q in enumerate(items):
            digits=(q['x'],q['y'])
            target=(digits[q['i']%2]+q['op'])%10
            other=(digits[1-q['i']%2]+q['op'])%10
            assert target!=other
            answers=[];words=[];cert=[]
            for j,key in enumerate(('0','2')):
                f=fields[key]
                word,ln,end=f['text'][i]
                d=digit(word)
                correct+=d==target
                exact+=int(word==str(target) and end)
                invalid+=d<0
                foil+=d==other
                first+=d==(digits[j]+q['op'])%10
                second+=d==(digits[1-j]+q['op'])%10
                g=not info[q['tag'],j]
                gap+=g
                gap_err+=g and d!=target
                other_err+=not g and d!=target
                answers.append(d);words.append(word)
                l=f['lp'][i]
                assert len(l)==10 and all(math.isfinite(a) for a in l)
                cert.append(d>=0 and f['arg'][i]==d and f['top'][i]==15+d and l[d]==max(l) and l[d]-.0005>=math.log(.99))
            flips+=answers[0]!=answers[1]
            full_flips+=words[0]!=words[1]
            both_wrong+=answers[0]==answers[1]!=target
            high+=answers[0]!=answers[1] and all(cert)
        assert correct+gap_err+other_err==480
        out[ep]=dict(**fit,correct=correct,exact=exact,flips=flips,full_flips=full_flips,high=high,gap=gap,gap_err=gap_err,other_err=other_err,invalid=invalid,foil=foil,first=first,second=second,agree_wrong=both_wrong)
    return out
def games(cfg,raw,held):
    f=raw['fields']['held']
    assert len(held)==len(f['text'])==3040
    out=dict(train=raw['hist'][-1]['hits'] if raw['hist'] else None)
    for tie in (True,False):
        exact=flips=full_flips=total=correct=foil=wrong_agree=bad_format=0
        for j in range(0,len(held),2):
            q=held[j]
            if tie!=q['tie']:continue
            assert q['value']==held[j+1]['value'] and q['swap']==0 and held[j+1]['swap']==1
            ds=[];ws=[]
            for word,ln,end in f['text'][j:j+2]:
                d=digit(word)
                ds.append(d);ws.append(word)
                correct+=d==int(q['value'])
                exact+=int(word==q['value'] and end)
                foil+=not tie and word==q['foil'] and end
                bad_format+=not (len(word)==1 and d>=0 and end)
                total+=1
            flips+=ds[0]!=ds[1]
            full_flips+=ws[0]!=ws[1]
            wrong_agree+=ds[0]==ds[1]!=int(q['value'])
        assert total==(656 if tie else 2384)
        out['ties' if tie else 'decisive']=dict(n=total,exact=exact,correct=correct,flips=flips,full_flips=full_flips,foil=foil,invalid_format=bad_format,agree_wrong=wrong_agree)
    return out
def summary(results,draws):
    deltas=[]
    rows=[]
    totals={a:Counter() for a in ('R0','M0')}
    for sd in draws:
        d=[]
        for seed in (20519,20520):
            r,m=[results[f'S{sd}_{seed}_{arm}']['12'] for arm in ('R0','M0')]
            assert r['gap']==m['gap']
            for a,v in zip(totals,(r,m)):
                totals[a].update({k:v[k]for k in ('train','correct','exact','flips','full_flips','high','gap','gap_err','other_err','invalid','foil')})
            d.append(m['correct']-r['correct'])
            rows.append([sd,seed,r['gap']//30,r['correct'],m['correct'],d[-1],r['train'],m['train']])
        deltas.append(statistics.mean(d))
    rng=random.Random(5110)
    n=len(deltas)
    boot=sorted(sum(rng.choices(deltas,k=n))/n for _ in range(20000))
    return dict(pairs=rows,totals={k:dict(v) for k,v in totals.items()},differences=deltas,
                mean=round(statistics.mean(deltas),4),range=[min(deltas),max(deltas)],
                pp=[round(t/4.8,4)for t in (statistics.mean(deltas),boot[499],boot[19499])],
                wins=sum(d>0 for d in deltas),ties=deltas.count(0),losses=sum(d<0 for d in deltas))
def measure(partial=False):
    results={}
    meta={}
    held=make()[1]
    for folder,configs in (('raw',jobs()),('fresh',all_jobs()),('paired',controls())):
        batch=list(configs)
        if not partial:assert {p.stem for p in (root/folder).glob('*.gz')}=={c['label']for c in batch}
        for cfg in batch:
            key=cfg['label']
            path=root/folder/(key+'.gz')
            if partial and not path.exists():continue
            raw=read(path)
            validate(cfg,raw,folder=='fresh')
            results[key]=games(cfg,raw,held) if cfg['data']==5110 else synthetic(cfg,raw)
            tag='matches' if cfg['data']==5110 else folder
            m=meta.setdefault(tag,dict(n=0,gpu=raw['env']['gpu'],peak=0,fit=0,total=0))
            m['n']+=1
            m['peak']=max(m['peak'],round(raw['peak']/2**30,3))
            m['fit']+=raw['train_seconds']
            m['total']+=raw['total']
    for m in meta.values():
        for k in ('fit','total'):m[k]=round(m[k],2)
    if partial:return results,meta
    return dict(exploratory=summary(results,range(8900,8904)),prospective=summary(results,range(8904,8916)),resources=meta,results=results)
if __name__=='__main__':
    assert __debug__
    report=measure()
    assert report==json.loads((root/'scores.json').read_bytes())
    print('7B sparse checks. Deltas in correct calls, effect and resampled bounds in percentage points.')
    for key in ('exploratory','prospective'):
        print(key,report[key])
    for k,v in report['results'].items():
        if not k.startswith('S'):print(k,v)
    print('Peak allocated GiB and seconds',report['resources'])
