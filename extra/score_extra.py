"""CPU-only replay of the extended analysis. All rates, all panels, no checkpoint selection."""
from pathlib import Path
import json,gzip,hashlib,math,statistics,random,sys
from collections import Counter
from sparse_data import inputs
from next36data import check36,ev
root=Path(__file__).resolve().parent
pkg=root.parent
def read(p):return json.loads(gzip.decompress(p.read_bytes()))
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pairs(folder):
    data={r['name']:r for r in json.loads((pkg/'evaluation'/(folder+'.json')).read_bytes()) if r['name']!='base'}
    names=sorted(data['20519_D0']['by_task'])
    assert len(names)==32
    print(folder,'paired code scores, DFT minus random SFT')
    for cutoff in (1,8):
        rng=random.Random(5110)
        diffs=[]
        for key in names:
            def score(m):
                c=[data[f'{seed}_{m}']['by_task'][key][1] for seed in (20519,20520)]
                return sum(c)/16 if cutoff==1 else sum(int(n>0) for n in c)/2
            diffs.append(score('D0')-score('R0'))
        draws=sorted(sum(rng.choices(diffs,k=32))/32 for i in range(20000))
        print('pass@'+str(cutoff),'mean and central 95% in points',*[round(100*v,3)for v in (statistics.mean(diffs),draws[499],draws[19499])],'better/tied/worse',sum(x>0 for x in diffs),diffs.count(0),sum(x<0 for x in diffs))
def grade(p,sd,baseline=False):
    r=read(p)
    if not baseline:
        assert r['env']['script']==hashfile(root/'train_extra.py')
        assert r['env']['kernels']==hashfile(pkg/'extension/kernels.py')
        assert r['spec']['label']==p.stem and r['spec']['data']==sd
        assert r['env']['hashes']==json.loads((pkg/'extension/1.5B.json').read_bytes())
        assert r['bank']['sha']==read(pkg/'local15'/f"{r['spec']['seed']}_D0.gz")['bank']['sha']
    assert len(r['hist'])==12 and all(len(h['log'])==40 and all(math.isfinite(v) for t in h['log']for v in t) for h in r['hist'])
    rows=check36(sd) if sd==8899 else inputs(sd)
    info=Counter((q['tag'],q['swap']) for q in rows['R0'] if q['cross'] and q['x']!=q['y'])
    good=bad=flip=high=invalid=conferrors=covered=n=0
    exact=ten=first_rule=x_rule=second_rule=alt=agree_wrong=single_wrong=whole=0
    test=[(i,q)for i,q in enumerate(ev(sd)) if q['new']]
    assert len(test)==240
    for j,(original,q) in enumerate(test):
        y=(q['x'],q['y'])[q['i']%2]
        target=(y+q['op'])%10
        ans=[];cert=[];words=[]
        for side,k in enumerate(('0','2')):
            a=r['field'][k]
            i=original if baseline else j
            text,ln,end=a['text'][i]
            words.append(text)
            digits=text.lstrip()[:1]
            pred=int(digits) if digits in list('0123456789') else -1
            exact+=int(text==str(target) and end)
            ten+=text=='10'
            x_rule+=text==str(q['x']+q['op'])
            first_rule+=text==str((q['x'],q['y'])[side]+q['op'])
            second_rule+=text==str((q['x'],q['y'])[1-side]+q['op'])
            alt+=text==str(((q['x'],q['y'])[1-q['i']%2]+q['op'])%10)
            single_wrong+=len(text)==1 and text.isdigit() and text!=str(target)
            ans.append(pred)
            good+=int(pred==target)
            invalid+=int(pred<0)
            gap=info[q['tag'],side]==0
            n+=gap
            bad+=gap and pred!=target
            covered+=not gap and pred!=target
            l=a['lp'][i]
            cert.append(pred>=0 and pred==a['arg'][i] and a['top'][i]==15+pred and l[pred]==max(l) and l[pred]-.0005>=math.log(.99))
            conferrors+=cert[-1] and pred!=target
        flip+=ans[0]!=ans[1]
        whole+=words[0]!=words[1]
        agree_wrong+=ans[0]==ans[1]!=target
        high+=ans[0]!=ans[1] and all(cert)
    assert good+bad+covered==480
    return dict(hits=r['hist'][-1]['hits'],correct=good,exact=exact,flips=flip,joint=high,invalid=invalid,high_errors=conferrors,gap_n=n,gap_errors=bad,other_errors=covered,
                whole_flips=whole,ten=ten,x_without_wrap=x_rule,first_without_wrap=first_rule,second_without_wrap=second_rule,foil=alt,one_digit_wrong=single_wrong,agree_wrong=agree_wrong,
                time=round(r.get('train_seconds',r.get('seconds')),3),GiB=round(r['peak']/2**30,3))
def measure(source,partial=False):
    out={}
    for rate in (100,200,400):
        for seed in (20519,20520):
            label=f'D{rate}_{seed}'
            p=(pkg/'local15'/f'{seed}_D0.gz') if rate==200 else (source/'sweep'/(label+'.gz'))
            if partial and not p.exists():continue
            spec=read(p)['spec']
            assert spec['rate']==rate and spec['seed']==seed and spec['dft']
            out[label]=grade(p,8899,rate==200)
    for sd in (8900,8901,8902,8903):
        if not partial and not (source/'sparse').exists():continue
        for name in ('R0','M0'):
            label=f'S{sd}_{name}'
            p=source/'sparse'/(label+'.gz')
            if partial and not p.exists():continue
            spec=read(p)['spec']
            assert spec['seed']==(20519 if sd<8902 else 20520) and spec['rate']==200 and not spec['dft']
            out[label]=grade(p,sd)
    for sd in (8902,8903):
        for arm in ('R0','M0'):
            key=f'C{sd}_{arm}'
            f=source/'crossed'/(key+'.gz')
            if partial and not f.exists():continue
            rec=read(f)
            assert rec['spec']==dict(seed=20519,rate=200,epochs=12,dft=False,data=sd,label=key)
            out[key]=grade(f,sd)
    for seed in (20519,20520):
        key='EvenDFT_'+str(seed)
        f=source/'factorial'/(key+'.gz')
        if partial and not f.exists():continue
        rec=read(f)
        assert rec['spec']==dict(seed=seed,rate=200,epochs=12,dft=True,data=8899,label=key)
        out[key]=grade(f,8899)
    return out
if __name__=='__main__':
    assert __debug__
    for fold in ['local15','cloud7']:pairs(fold)
    rows=measure(Path(sys.argv[1]) if len(sys.argv)>1 else root,len(sys.argv)>1)
    for k,v in rows.items():print(k,v)
    if len(sys.argv)>1:(Path(sys.argv[1])/'results.json').write_text(json.dumps(rows,indent=2))
    else:assert rows==json.loads((root/'results.json').read_bytes())
