import random,collections
from panel import fmt,r
def build(sd):
    pairs0,rest,shared={},[],{}
    for ww in '01':
        rows=r.allocation(sd,'U',int(ww))
        shared[ww]=rows
        if ww=='0':
            for k,v in enumerate(rows):
                if v['cross']:
                    pairs0.setdefault((v['idx'],v['x']),{})[int(v['x']!=v['y'])]=k
                else:rest.append(k)
    assert len(pairs0)==40 and len(rest)==240
    rr=random.Random(789+sd);keys=sorted(pairs0);rr.shuffle(keys);rr.shuffle(rest)
    idx=[];which={}
    for i,(tag,x) in enumerate(keys):
        a=pairs0[tag,x]
        batch=[a[0],a[1]]+rest[6*i:6*i+6];rr.shuffle(batch);idx.extend(batch)
        u=tag%2;v=(tag+x)%2
        for k,b in dict(H=u,J=1-u,M=v,P=1-v,R=rr.randrange(2),E=0,F=1).items():
            which.setdefault(k,set()).add(a[b])
    assert sorted(idx)==list(range(320))
    out={}
    for k,picked in which.items():
        for ww in '01':
            b=[]
            for j in idx:
                s=dict(shared[ww][j],swap=int(j in picked))
                s['text']=fmt(s,2*s['swap'])
                b.append(s)
            out[k+ww]=b
    return out
def check35(sd):
    g=build(sd)
    for a,b in g.items():
        base=g['E'+a[1]]
        assert all(all(r[k]==s[k] for k in ['tag','idx','x','y','op','cross','value']) for r,s in zip(b,base))
        assert len(set(r['text']for r in b))==240
        for j in range(0,len(b),8):assert sum(q['swap']for q in b[j:j+8])==1
        if a[0] in 'HJMP':
            def counts(arm):return collections.Counter((q['op'],q['swap'],q['x']!=q['y']) for q in arm if q['cross'])
            assert counts(b)==counts(g['H'+a[1]])
        for i in range(4):
            for rot in [0,1]:
                sub=[q for q in b if q['idx']==i and q['cross'] and q['swap']==rot]
                assert len(sub)==10
                if a[0]!='R':
                    for key in ('x','y','value'):
                        assert sorted(int(q[key])for q in sub)==list(range(10))
                    h=sum(r['x']!=r['y']for r in sub)
                    assert h in ([5] if a[0]in 'MP'else[0,10])
    return g
if __name__=='__main__':
    for s in (8855,8877):
        g=check35(s);print(s,r.policy(s),{a:[sum(q['idx']==j and q['swap'] and q['x']!=q['y'] for q in b) for j in range(4)]for a,b in g.items()if a[1]=='0'})
