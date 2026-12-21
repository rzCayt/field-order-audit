"""Independent verification using only raw text/token IDs and direct enumeration."""
from pathlib import Path
import json,gzip,hashlib,statistics as st
from collections import Counter
p=Path(__file__).resolve().parent
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def verify():
    outcomes=json.loads((p/'lowscores.json').read_bytes())
    text=json.loads((p/'real/questions.json').read_bytes())
    ans=json.loads((p/'real/answers.json').read_bytes())
    matches=json.loads((p.parent/'matches/2024-25.json').read_bytes())['matches']
    scores=[x['score']['ft'] for x in matches if len(set(x['score']['ft']))==2]
    gold=[str((((x,y)[group%2])+int(group<2))%10)for _ in range(2)for group in range(4)for i in range(10)for j in [(i+5)%10]for x,y in [(i,j),((i+2)%10,j),(i,(j+2)%10)]]
    assert len(scores)==287 and len(gold)==240
    print('Table digit distribution',sorted(Counter(ans.values()).items()))
    for arm in ('base','R','D','M'):
        runs=sorted((p/'lowruns').glob(arm+'*.gz'))
        assert len(runs)==(1 if arm=='base'else 24)
        for f in runs:
            raw=read(f)
            expected=outcomes['individual'][f.stem]
            for task,y in [('tables',[int(ans[t['id']])for t in text]),('games',[z for x in scores for z in x])]:
                digits,top=zip(*raw['external'][task])
                for k,seq in [('digit',digits),('top',top)]:
                    ref=[n+15*(k=='top')for n in y]
                    for order in (0,1):
                        assert sum(u==v for u,v in zip(seq[order::2],ref,strict=True))==expected[task][k][order]
                    assert sum(a!=b for a,b in zip(seq[::2],seq[1::2]))==expected[task][k+'_flip']
            if arm=='base':continue
            res=raw['fields']['12']
            both=res['0']['text']+res['2']['text']
            assert sum(s.lstrip()[:1]==v for (s,_,e),v in zip(both,gold*2,strict=True))==expected['correct']
            assert sum(s==v and e for (s,_,e),v in zip(both,gold*2,strict=True))==expected['exact']
            for fmt,seq in raw['rewrites'].items():
                assert sum(top==15+int(v) for (_,top),v in zip(seq,gold,strict=True))==expected['format'][fmt]
        if arm!='base':
            gains=[sum(pair)/9.6-sum(ref)/9.6 for pair,ref in zip(outcomes['draws'][arm],outcomes['draws']['R'])]
            print(arm,'gain vs R by draw (pp)',[round(x,3)for x in gains],'wins/ties/losses',sum(v>0 for v in gains),gains.count(0),sum(v<0 for v in gains))
    older=p/'restored'
    if older.is_dir():
        from score import synthetic
        from sparse_dft import runs
        for cfg in runs():
            if cfg['rate']==25:
                data=read(older/(cfg['label']+'.gz'))
                assert data['spec']==cfg and len(data['hist'])==12
                ev=synthetic(cfg,data)['12']
                old=json.loads((p/'sparse_dft_scores.json').read_bytes())[cfg['label']]
                assert all(ev[k]==old[k] for k in ['exact','correct','flips','train'])
        print('Independent replay of the 8 recovered prior traces passed.')
    print('Verified all 73 external evaluations, 72 paired-adapter fits and the rewritten inputs.')
if __name__=='__main__':verify()
