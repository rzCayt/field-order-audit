"""CPU replay of the field selection study. No external packages or model downloads."""
import sys, math, json, gzip, zipfile
from pathlib import Path
from collections import Counter
from bisect import bisect_left, bisect_right
from next36data import check36, ev, fmt

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Run without -O to retain consistency checks.')
train = check36(8899)
items = ev(8899)
assert len(items)==480
counts = Counter((arm,t['tag'],t['swap']) for arm,rows in train.items()
                 for t in rows if t['cross'] and t['x']!=t['y'])
print('Random counts per policy and order:', sorted(counts['R0',t,s] for t in {q['tag'] for q in items} for s in (0,1)))

def auc(good,bad):
    if not good or not bad:
        return float('nan')
    b=sorted(bad)
    return sum(bisect_left(b,x)+bisect_right(b,x) for x in good)/(2*len(good)*len(b))

def score(z,arm,digits):
    run=json.loads(gzip.decompress(z.read(arm+'.gz')))
    assert len(run['hist'])==12 and run['hist'][-1]['hits']==640
    assert all(len(h['log'])==40 for h in run['hist'])
    assert all(len(run['res'][str(k)]['text'])==480 for k in (0,2,7))
    data=[]
    for j,q in enumerate(items):
        x,y=q['x'],q['y']
        role=(q['i']%2)^int(arm[1])
        gold=((x,y)[role]+q['op'])%10
        foil=((y,x)[role]+q['op'])%10
        assert (y-x)%10 in (3,5,7)
        for k in (0,2,7):
            rec=run['res'][str(k)]
            value,_,stop=rec['text'][j]
            first=value.lstrip()[:1]
            pred=int(first) if first in list('0123456789') else -1
            lp=rec['lp'][j]
            assert len(lp)==10 and all(math.isfinite(v) and v<=0 for v in lp)
            best,second=sorted(lp,reverse=True)[:2]
            match=rec['arg'][j]==pred and rec['top'][j]==digits[pred] and lp[pred]==best
            high=match and best-.0005>=math.log(.99)
            n=counts[arm,q['tag'],k//2] if k!=7 and q['new'] else None
            if k!=7:
                assert (pred==gold)==(value==str(gold) and bool(stop))
            if q['new'] and k!=7:
                assert pred in (gold,foil)
                if arm[0] in 'HJ':
                    assert n in (0,10) and (n==0 or pred==gold)
            data.append(dict(arm=arm,j=j,k=k,ok=pred==gold,pred=pred,high=high,
                             gap=round(best-second,3),n=n,new=q['new'],tag=q['tag'],op=q['op']))
    return data

def report(rows,label):
    base=[x for x in rows if x['k']!=7 and x['new']]
    rewrite=[x for x in rows if x['k']==7 and x['new']]
    common=[x for x in rows if x['k']!=7 and not x['new']]
    assert len(base)==2*len(rewrite)==len(common)
    pairs=list(zip(base[::2],base[1::2]))
    assert all((a['arm'],a['j'],a['k'])==(b['arm'],b['j'],0) and b['k']==2 for a,b in pairs)
    flips=[(a,b) for a,b in pairs if a['pred']!=b['pred']]
    both=sum(a['high'] and b['high'] for a,b in flips)
    acc=lambda v: str(sum(a['ok'] for a in v))+'/'+str(len(v))
    print(label,'accuracy',acc(base),'flips',len(flips),'both high flips',both,
          'pairs',len(pairs),'rewrite',acc(rewrite),'common',acc(common))
    if label=='Even':
        print('  frequent operation by order',*[acc([x for x in common if x['k']==k]) for k in (0,2)])
    if not flips:
        return
    supported=[x['gap'] for x in base if x['ok'] and x['n']==10]
    missing=[x['gap'] for x in base if x['ok'] and x['n']==0]
    errors=[x['gap'] for x in base if not x['ok']]
    assert len(errors)==len(flips) and len(supported)==len(pairs)
    print('  AUROC pooled / unsupported / supported correct vs errors',
          *(round(auc(g,errors),5) for g in (supported+missing,missing,supported)))
    if len(label)>2:
        prefer=Counter((a['gap']>b['gap'])-(a['gap']<b['gap'])
                       for left,right in flips for a,b in [(left,right) if left['ok'] else (right,left)])
        print('  larger margin correct / tied / wrong',prefer[1],prefer[0],prefer[-1])
        print('  high-confidence single calls',acc([x for x in base if x['high']]))
        print('  errors by operation', Counter(x['op'] for x in base if not x['ok']))
        print('  flip counts by policy',Counter(a['tag'] for a,b in flips))
        print('  mixed cells',sum(0<c<30 for c in Counter((x['arm'],x['tag']) for x in base if not x['ok']).values()))

def main(root):
    for size in ('1.5B','7B'):
        with zipfile.ZipFile(root/(size+'.zip')) as z:
            layout=json.loads(z.read('layout.json'))
            assert layout['ev']==items
            if size=='7B':
                run=json.loads(gzip.decompress(z.read('H0.gz')))['res']
                for k in (0,2,7):
                    print(fmt(items[90],k).strip(),run[str(k)]['text'][90][0],
                          'best digit log probability',max(run[str(k)]['lp'][90]))
            for arm,rows in train.items():
                assert layout['pick'][arm]==[i for i,t in enumerate(rows) if t['swap']]
            data={arm:score(z,arm,layout['digits']) for arm in train}
            print(size,json.loads(z.read('end.json'))['seconds'],'seconds')
            for arms,label in [('HJ','Concentrated'),('MP','Even'),('R','Random')]:
                report([x for a,rows in data.items() if a[0] in arms for x in rows],label)
            for a in ('H0','H1','J0','J1'):
                report(data[a],a)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
