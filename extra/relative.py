"""Relative field tracking on identical test triples.
The metric checks modulo-10 changes and never reads the gold output digit.
It does need the intended field. A correct delta is compatible with a
systematic offset, so this is a diagnostic, not an exact-answer metric.
"""
from pathlib import Path
from collections import Counter
import json,gzip,zipfile,sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'extension'))
from next36data import check36,ev
def report(size):
    counts=Counter()
    examples=check36(8899)
    items=ev(8899)
    with zipfile.ZipFile(root/'original'/(size+'.zip'))as z:
        for arm in ('H0','H1','J0','J1','M0','M1','P0','P1','R0','R1'):
            support=Counter((x['tag'],x['swap'])for x in examples[arm]if x['cross']and x['x']!=x['y'])
            results=json.loads(gzip.decompress(z.read(arm+'.gz')))['res']
            for j in range(0,len(items),3):
                q=items[j]
                if not q['new']:continue
                for k in (0,2):
                    side=q['i']%2 ^ int(arm[1])
                    label='random' if arm[0]=='R' else 'even' if arm[0] in 'MP' else 'supported' if support[(q['tag'],k//2)] else 'gap'
                    responses=results[str(k)]['text'][j:j+3]
                    assert all(x[0] in list('0123456789') and x[-1] for x in responses)
                    t,u,v=[int(x[0])for x in responses]
                    delta=((u-t)%10,(v-t)%10)
                    track='target' if delta==((2,0),(0,2))[side]else 'other' if delta==((2,0),(0,2))[1-side]else 'neither'
                    counts[label,track]+=1
    for label in ('supported','gap','random','even'):
        print('Relative test',size,label,'target/other/neither',*[counts[label,k] for k in ('target','other','neither')])
for size in ('1.5B','7B'):report(size)
