"""Check relative changes in the generated digits; uses field mapping, no absolute digit label."""
from pathlib import Path
import json,gzip,sys
from collections import Counter
from sparse_data import inputs
from next36data import ev
home=Path(__file__).resolve().parent
def audit(source):
    def read(p):return json.loads(gzip.decompress(p.read_bytes()))
    for rate in (100,200,400):
        for seed in (20519,20520):
            run=read(source/'sweep'/f'D{rate}_{seed}.gz') if rate!=200 else read(home.parent/'local15'/f'{seed}_D0.gz')
            inds=[j for j,r in enumerate(ev(8899)) if r['new']]
            vals={}
            for f in ('0','2'):
                text=run['field'][f]['text']
                if len(text)==480:text=[text[i]for i in inds]
                assert len(text)==240
                vals[f]=[z[0] for z in text]
            out=Counter()
            for j in range(0,240,3):
                t=ev(8899)[inds[j]]
                field=t['i']%2
                if vals['0'][j]!=vals['2'][j]:out['base disagreements']+=1
                for f in ('0','2'):
                    triple=vals[f][j:j+3]
                    if any(s not in list('0123456789')for s in triple):
                        out['malformed']+=1
                        continue
                    y,dx,dy=map(int,triple)
                    delta=((dx-y)%10,(dy-y)%10)
                    if delta==((2,0),(0,2))[field]:out['target']+=1
                    elif delta==((0,2),(2,0))[field]:out['other']+=1
                    else:out['neither']+=1
            assert sum(out[k] for k in ('malformed','target','other','neither'))==160
            print(rate,seed,dict(out))
if __name__=='__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else home)
