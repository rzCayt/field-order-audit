"""Sensitivity and denominators for the reviewed report. Only saved output and stdlib required."""
from pathlib import Path
from collections import Counter
import sys, json, zipfile, statistics, random, math, gzip
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'original'))
from replay import score,items,counts,train
if not __debug__:raise RuntimeError('Keep validation enabled')

def panel(size):
    with zipfile.ZipFile(root/'original'/(size+'.zip')) as z:
        digits=json.loads(z.read('layout.json'))['digits']
        blocks=Counter()
        for arm in ('H0','H1','J0','J1'):
            cases=[t for t in score(z,arm,digits) if t['k']!=7 and t['new']]
            assert len(cases)==480
            for a,b in zip(cases[::2],cases[1::2]):
                assert a['j']==b['j'] and {a['k'],b['k']}=={0,2}
                j=a['j']
                x=(j%30)//3
                assert items[j]['x']==(x+2*(j%3==1))%10 and items[j]['y']==(x+5+2*(j%3==2))%10
                hit=a['pred']!=b['pred'] and a['high'] and b['high']
                blocks[(x,'pairs')]+=1
                blocks[(x,'high')]+=hit
                blocks[(x,'flip')]+=a['pred']!=b['pred']
                blocks[(arm,'high')]+=hit
                blocks[(arm,'flip')]+=a['pred']!=b['pred']
        print(size,'flip, joint high out of 240 by branch',[(t,blocks[(t,'flip')],blocks[(t,'high')])for t in ('H0','H1','J0','J1')])
        assert all(blocks[(x,'pairs')]==96 for x in range(10))
        for metric in ('flip','high'):
            vals=[blocks[(x,metric)]for x in range(10)]
            rng=random.Random(5110)
            sims=sorted(sum(rng.choices(vals,k=10)) for _ in range(20000))
            print('  ',metric,vals,'total',sum(vals),'central 95% resampled x-block range, percent',*[round(sims[i]/9.6,2) for i in (499,19499)])
def extra(folder):
    print(folder,'follow-up checks')
    saved=json.loads((root/'evaluation'/(folder+'.json')).read_bytes())
    data={}
    for row in saved:
        r=json.loads(gzip.decompress((root/folder/(row['name']+'.gz')).read_bytes()))
        if row['name']=='base':continue
        assert row['fit']==r['hist'][-1]['hits'] and row['seconds']==r['seconds']
        a=r['spec']['method']
        pos=Counter()
        lengths=[]
        for j,v in enumerate(items):
            for k in ('0','2'):
                x,y=v['x'],v['y']
                if k=='2':x,y=y,x
                out,n,eos=r['field'][k]['text'][j]
                lengths.append(n-eos)
                pos['second']+=out==str((y+v['op'])%10)
                pos['rule']+=out==str(((x,y)[v['op']]+v['op'])%10)
        print(' ',row['name'],'second, copy-first/add-second matches /960',pos['second'],pos['rule'],
              'generated field tokens excluding EOS',dict(Counter(lengths)))
        data.setdefault(a,[]).append((row,r))
    for m,rec in data.items():
        assert len(rec)==2
        lengths=[n-stop for _,r in rec for _,n,stop in r['code']['samples']]
        assert len(lengths)==512
        print(' ',m,'sampled code tokens without EOS',sum(lengths),round(statistics.mean(lengths),4),
              'training hits by checkpoint',[[r['hist'][j]['hits'] for j in (1,5,11)] for _,r in rec])
        v=sum(t['code']['all']['valid'] for t,_ in rec)
        c=sum(t['code']['all']['p1'] for t,_ in rec)
        print(' ',m,'evaluable, correct /512',v,c,'evaluable%, conditional%, pass@1%',
              *[round(x,3) for x in (100*v/512,100*c/v,100*c/512)])
        print('  train/check GPU hours, end-to-end branch hours, max allocated GiB',
              round(sum(r['seconds']for _,r in rec)/3600,5),round(sum(r['total']for _,r in rec)/3600,5),
              round(max(r['peak']for _,r in rec)/2**30,3))
    print('All eight fit/check GPU hours',sum(r['seconds'] for rr in data.values()for _,r in rr)/3600)
    tags=sorted({q['tag']for q in items})
    for _,r in sorted(data['H0'],key=lambda t:t[1]['spec']['seed']):
        errors=Counter()
        for j,v in enumerate(items):
            if not v['new']:continue
            gold=str(((v['x'],v['y'])[v['i']%2]+v['op'])%10)
            for k in ('0','2'):
                if r['field'][k]['text'][j][0]!=gold:errors[v['tag']]+=1
        print('H0 errors /60 by policy',r['spec']['seed'],[(tag,errors[tag])for tag in tags])
if __name__=='__main__':
    for pos in (0,1):
        hit=sum(int(q['value'])==((q['x'],q['y'])[q['swap']^pos]+q['op'])%10 for q in train['R0'])
        assert hit==480
        print('Random training rows: position',pos+1,'fits',hit,'of 640')
    from itertools import product
    for m in (2,4,10):
        gaps=sum(len(set(p))==1 for p in product(range(2),repeat=m))
        assert gaps==2
        print('Coverage calculation for m =',m,'any gap across four independent alias pairs',1-(1-gaps/2**m)**4)
    for size in ['1.5B','7B']:panel(size)
    for dataset in ['local15','cloud7']:extra(dataset)
