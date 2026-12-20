from next35data import check35
import random,collections
from panel import fmt,r
def names(sd):
    tags=list('BFKRDMNS');random.Random(926+sd).shuffle(tags);return tags
def ev(sd):
    v=[];tags=names(sd)
    for group in [0,1]:
        for q in r.validation(sd):
            v.append(dict(q,tag=tags[q['i']+4*group],twin=group))
    return v
def check36(sd):
    raw=check35(sd);tags=names(sd);data={}
    def bag(v):return sorted((z['idx'],z['op'],z['x'],z['y'],z['swap'],z['text'].replace('Policy '+z['tag'],'Policy _'),z['value'])for z in v)
    for arm in 'HJMPR':
        for w in '01':
            cold=raw['E'+w];roll=raw['R'+w]
            rows=[]
            for j,q in enumerate(cold):
                for k in [0,1]:
                    i=q['idx'];h=i%2^(i//2)
                    info=int(q['x']!=q['y'])
                    sel=dict(H=h,J=1-h,M=h^(q['x']%2),P=1-h^(q['x']%2),R=info if roll[j]['swap'] else 1-info)[arm]
                    swap=int(q['cross'] and (sel^k)==info)
                    z=dict(q,tag=tags[i+4*k],swap=swap,twin=k)
                    z['text']=fmt(z,2*swap);rows.append(z)
            data[arm+w]=rows
            assert len(rows)==640 and len({q['text']for q in rows})==480
            for j in range(0,640,16):
                b=rows[j:j+16];base=data['H'+w][j:j+16]
                assert bag(b)==bag(base)
                assert all((q['tag'],q['value'],q['x'],q['y'],q['op'])==(v['tag'],v['value'],v['x'],v['y'],v['op']) for q,v in zip(b,base))
                assert sum(q['swap']for q in b)==2
            for tag in tags:
                for side in (0,1):
                    q=[t for t in rows if t['tag']==tag and t['cross'] and t['swap']==side]
                    assert len(q)==10
                    if arm!='R':
                        for kk in ['x','y','value']:assert sorted(int(z[kk])for z in q)==list(range(10))
                        assert sum(z['x']!=z['y']for z in q)in ([0,10]if arm in 'HJ'else [5])
    return data
if __name__=='__main__':
    sd=8899;g=check36(sd);print(names(sd),len(ev(sd)),[(a,[sum(z['tag']==tag and z['swap']and z['x']!=z['y']for z in v)for tag in names(sd)])for a,v in g.items()if a[-1]=='0'])
