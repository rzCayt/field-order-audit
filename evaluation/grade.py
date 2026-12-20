"""Recompute field and code metrics directly from the saved model outputs."""
from pathlib import Path
from functools import lru_cache
import gzip,json,sys,statistics,hashlib,math
from limited import solve,same
HOME=Path(__file__).resolve().parent
EXT=HOME.parent/'extension'
sys.path.insert(0,str(EXT))
from next36data import ev,check36
if not __debug__:raise RuntimeError("Validation requires assertions")
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
prompts=json.loads((EXT/'prompts.json').read_bytes())
tests=read(HOME/'tests.json.gz')
keys=[q['id'] for q in prompts]
assert len(keys)==len(set(keys))==32 and set(keys)==set(tests)
references={t:solve(c['canonical'],c['inputs']) for t,c in tests.items()}
assert sum(len(x) for x in references.values())==10044
@lru_cache(maxsize=20000)
def accepted(task,text):
    sample=tests[task]
    if not text.strip().startswith('return '):return False,False
    try:
        ans=solve(text,sample['inputs'],sample['names'])
        ref=references[task]
        return True,len(ans)==len(ref) and all(same(x,y,sample['tolerance'] or 1e-7) for x,y in zip(ans,ref))
    except Exception:
        return False,False

def code(data):
    assert data['ids']==keys and len(data['samples'])==256 and len(data['greedy'])==32
    out={}
    for j,name in enumerate(keys):
        vals=data['samples'][8*j:8*j+8]
        oks=[accepted(name,s[0]) for s in vals]
        out[name]=[int(accepted(name,data['greedy'][j][0])[1]),sum(ok for valid,ok in oks),sum(valid for valid,ok in oks)]
    stats={}
    for family in ('Mbpp','HumanEval','all'):
        group=[v for k,v in out.items() if family=='all' or k.startswith(family+'/')]
        stats[family]={'n':len(group),'greedy':sum(z[0] for z in group),'p1':sum(z[1] for z in group),
                       'p8':sum(z[1]>0 for z in group),'valid':sum(z[2] for z in group)}
    return stats,out
items=ev(8899)
train=check36(8899)
def analyze(path):
    raw=read(path)
    for f,h in raw['env']['files'].items():
        # Source may have platform-specific CRLF after checkout. Compare original bytes.
        if f=='plan.md':
            assert h=='2563f8ad5f2ae800834340afa3b5e8e0cbf675359b0ac7b6b7fd7a9883b529b4'
            h='f4900263c08d328e3b17d45f8221d6bda3f39fb99b856f204a3ef4a7ec02381b'
        assert hashlib.sha256((EXT/f).read_bytes()).hexdigest()==h,f
    stats,detail=code(raw['code'])
    row={'name':path.stem,'code':stats,'by_task':detail}
    if path.stem=='base':return row
    s=raw['spec']
    arm=s['arm']
    assert path.stem==str(s['seed'])+'_'+s['method']
    assert s['dft']==(s['method']=='D0') and arm==('R0' if s['dft'] else s['method'])
    assert s['rate']==200 and s['epochs']==len(raw['hist'])==12
    assert s['seed'] in (20519,20520) and raw['bank']['seeds']==[s['seed']]
    assert all(len(h['log'])==40 and all(t[3]==32 and all(map(math.isfinite,t)) for t in h['log']) for h in raw['hist'])
    for step in (1,5,11):assert len(raw['hist'][step]['length_probe'])==32
    row.update(fit=raw['hist'][-1]['hits'],seconds=raw['seconds'],total=raw['total'],peak=raw['peak']/2**30,
        probe=[statistics.mean(v[1]-v[2] for v in raw['hist'][step]['length_probe']) for step in (1,5,11)],
        loss=[statistics.mean(t[0] for t in h['log'])for h in raw['hist']],
        entropy=[statistics.mean(t[1] for t in h['log'])for h in raw['hist']])
    row.update(correct=0,common=0,rewrite=0,flips=0,high=0,foil=0,invalid=0,exact=0,both=0,
               supported=0,unsupported=0,pos_copy=0,pos_add=0)
    info={(name,u):sum(t['tag']==name and t['cross'] and t['swap']==u and t['x']!=t['y'] for t in train[arm])
          for name in {q['tag'] for q in items} for u in (0,1)}
    for fmt in ('0','2','7'):
        assert all(len(raw['field'][fmt][k])==480 for k in ('text','lp','arg','top'))
    for i,q in enumerate(items):
        x,y=q['x'],q['y']
        role=q['i']%2
        gold=((x,y)[role]+q['op'])%10
        foil=((y,x)[role]+q['op'])%10
        pair=[];hi=[]
        for fmt in ('0','2','7'):
            rec=raw['field'][fmt]
            val,ln,stop=rec['text'][i]
            f=val.lstrip()[:1]
            guess=int(f) if f in list('0123456789') else -1
            if fmt!='7':
                pos=int(fmt=='2')^q['op']
                row['pos_add' if q['op'] else 'pos_copy']+=guess==((x,y)[pos]+q['op'])%10
            if not q['new']:
                if fmt!='7':row['common']+=guess==gold
                continue
            if fmt=='7':
                row['rewrite']+=guess==gold
                continue
            pair.append(guess)
            row['correct']+=guess==gold
            row['exact']+=int(val==str(gold) and stop)
            row['invalid']+=guess<0
            row['foil']+=guess==foil
            row['supported' if info[q['tag'],int(fmt)//2] else 'unsupported']+=guess==gold
            lp=rec['lp'][i]
            assert len(lp)==10 and all(math.isfinite(l) and l<=0 for l in lp)
            hi.append(guess>=0 and rec['arg'][i]==guess and rec['top'][i]==raw['env']['digits'][guess]
                      and lp[guess]==max(lp) and lp[guess]-.0005>=math.log(.99))
        if pair:
            row['both']+=pair==[gold,gold]
            row['flips']+=pair[0]!=pair[1]
            row['high']+=pair[0]!=pair[1] and all(hi)
    return row

def collect(folder,partial=False):
    required=['base']+[str(seed)+'_'+method for seed in (20519,20520) for method in ('R0','D0','M0','H0')]
    records=[]
    for name in required:
        path=folder/(name+'.gz')
        if partial and not path.exists():continue
        records.append(analyze(path))
    print('run fit/640 field/480 rewrite/240 flips/240 high/240 greedy/32 sampled/256 pass8/32 MBPP@1/184 MBPP@8/23 HumanEval@1/72 HumanEval@8/9 train_s peak_GiB')
    for r in records:
        c=r['code']
        print(r['name'],*[r.get(u,'-') for u in ('fit','correct','rewrite','flips','high')],c['all']['greedy'],
            *[c[f][k] for f in ('all','Mbpp','HumanEval') for k in ('p1','p8')],round(r.get('seconds',0),2),round(r.get('peak',0),3))
        if 'fit' in r:
            print('  position copy, add /480',r['pos_copy'],r['pos_add'],'foil',r['foil'],'invalid',r['invalid'],'exact',r['exact'],'greedy lengths',r['probe'])
    if not partial:
        for method in ('R0','D0','M0','H0'):
            rr=[r for r in records if r['name'].endswith(method)]
            assert len(rr)==2
            print(method,'combined',sum(r['correct']for r in rr),sum(r['rewrite']for r in rr),
                  'pass1/8 %',*[round(sum(r['code']['all'][k]for r in rr)*100/n,2)for k,n in [('p1',512),('p8',64)]])
    return records
if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else HOME.parent/'local15'
    rows=collect(folder,'--partial' in sys.argv)
    if '--json' in sys.argv:
        with Path(sys.argv[sys.argv.index('--json')+1]).open('x',encoding='utf8') as f:json.dump(rows,f,indent=1)
