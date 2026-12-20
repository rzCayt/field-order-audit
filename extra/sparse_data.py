from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extension'))
from next36data import check36,fmt
def inputs(sd):
    original=check36(sd)
    result={}
    for arm in ('R0','M0'):
        rows=[]
        for q in original[arm]:
            z=q.copy()
            if q['cross'] and q['x']!=q['y'] and q['x'] not in (0,5):
                z['x']=z['y']=(q['x'],q['y'])[q['idx']%2]
            z['text']=fmt(z,2*z['swap'])
            assert ((z['x'],z['y'])[q['idx']%2]+z['op'])%10==int(q['value'])
            rows.append(z)
        result[arm]=rows
    a,b=result['R0'],result['M0']
    assert all({k:v for k,v in x.items()if k not in ('text','swap')}=={k:v for k,v in y.items()if k not in ('text','swap')} for x,y in zip(a,b))
    def bag(batch):return sorted((x['text'].replace('Policy '+x['tag'],'Policy _'),x['value']) for x in batch)
    for j in range(0,640,16):assert bag(a[j:j+16])==bag(b[j:j+16])
    for arm,v in result.items():
        cells=Counter((x['tag'],x['swap'])for x in v if x['cross'])
        hits=Counter((x['tag'],x['swap'])for x in v if x['cross'] and x['x']!=x['y'])
        assert len(cells)==16 and set(cells.values())=={10}
        assert all(hits[t,0]+hits[t,1]==2 for t,i in cells)
        if arm=='M0':assert len(hits)==16
        if arm=='R0' and sd in (8900,8901):assert 16-len(hits)=={8900:4,8901:8}[sd]
    return result
if __name__=='__main__':
    for s in (8900,8901):print(s,[(k,len(v))for k,v in inputs(s).items()])
