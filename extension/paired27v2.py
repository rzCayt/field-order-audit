"""Draw a controlled set of interchangeable answer-equivalent cases; no model dependencies."""
import random,collections,itertools
def policy(sd):
    p=list('BFKR')
    random.Random(sd).shuffle(p)
    return p
def prompt(tag,x,y,t,style=0,hint=None):
    op=['Copy the selected digit.','Add one to the selected digit modulo 10.'][t]
    if style:op=['Report the chosen number.','Give the successor of the chosen number, wrapping 9 to 0.'][t]
    a='Policy '+tag+' selects '+('X or Y' if hint is None else 'XY'[hint])+'.'
    return (a+' '+op+f'\nX={x}, Y={y}' if not style else op+f'\nY={y}, X={x}. '+a)+'\nDigit:\n'
def allocation(sd,arm,w):
    pol=policy(sd)
    rng=random.Random(sd+71)
    r=list(itertools.product(range(5),range(8)));rng.shuffle(r)
    out=[]
    for a,h in r:
        batch=[];dx=(0,0,0,0,2,4,6,8)[h]
        for x in [a,a+5]:
            y=(x+dx)%10
            # Counterbalance which nonzero offsets cross; baseline exposure is held fixed.
            selected=([4,7] if (sd//2)%2==0 else [5,6])
            cross={'Z':False,'A':h in [0,1],'I':h in selected,'U':h==0 or h==selected[(sd//10)%2]}[arm]
            for tag in range(4):
                role=(tag%2)^w
                original=tag//2;op=original^cross
                batch.append(dict(tag=pol[tag],idx=tag,x=x,y=y,op=op,cross=int(cross),text=prompt(pol[tag],x,y,op),value=str(((x,y)[role]+op)%10)))
        rng.shuffle(batch);out+=batch
    return out
def validation(sd):
    rows=[];p=policy(sd)
    for i in range(4):
        for new in [0,1]:
            op=i//2^new
            for x in range(10):
                y=(x+5)%10
                for a,b in [(x,y),((x+2)%10,y),(x,(y+2)%10)]:
                    rows.append(dict(i=i,new=new,op=op,tag=p[i],x=a,y=b))
    return rows
def check(sd):
    data={k+str(w):allocation(sd,k,w)for k in 'ZAIU'for w in range(2)}
    for k,rows in data.items():
        assert len(rows)==320 and sum(q['x']==q['y']for q in rows)==160
        for j in range(4):
            a=[q for q in rows if q['idx']==j];b=[q for q in a if q['cross']]
            assert len(b)==(0 if k[0]=='Z' else 20)
            assert sum(q['x']!=q['y']for q in b)==dict(Z=0,A=0,I=20,U=10)[k[0]]
            assert sorted(collections.Counter(q['value']for q in a).values())==[8]*10
        for i in range(0,len(rows),8):
            q=rows[i:i+8];r=data['Z0'][i:i+8]
            assert sorted(t['value']for t in q)==sorted(t['value']for t in r)
            for key in ('x','y','op','tag'):assert sorted(t[key]for t in q)==sorted(t[key]for t in r)
        assert all((q['y']-q['x'])%10 in [3,5,7] for q in validation(sd))
    return data
if __name__=='__main__':
    for sd in [8811,8833,8855]:
        sets=check(sd);print(sd,policy(sd),len(sets),len(validation(sd)))
