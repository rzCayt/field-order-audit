from pathlib import Path
import hashlib,json,random
from collections import Counter
root=Path(__file__).resolve().parent
CHECK={'2022-23':'8d09f0f9846981626cdfec48903e1f21e7c79aabe6f92535c9e092e8e79b808b',
       '2023-24':'03e13eafbf78dfe00d7e89dd3bf6643986eb6e8fd86c7664aeb8c5bc0bed88d0'}
def read(season):
    raw=(root.parent/'matches'/(season+'.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==CHECK[season]
    rows=json.loads(raw)['matches']
    assert len(rows)==len({(x['team1'],x['team2'])for x in rows})==380
    assert all(0<=i<=9 for q in rows for i in q['score']['ft'])
    return rows
def tied(r):
    x,y=r['score']['ft']
    return x==y
def example(r,side,wording,swap):
    a,b=r['team1'],r['team2']
    u=(a,b)[side]
    x,y=r['score']['ft']
    question=(f'How many goals did {u} score?',f'Give the number of goals scored by {u}.')[wording]
    parts=[f'Home goals={x}',f'Away goals={y}']
    if swap:parts.reverse()
    text=f'Home team: {a}. Away team: {b}.\n'+', '.join(parts)+'\n'+question+'\nGoals:\n'
    return dict(text=text,value=str((x,y)[side]),team=side,word=wording,swap=swap,tie=tied(r),date=r['date'],foil=str((y,x)[side]))
def make():
    train,test=read('2022-23'),read('2023-24')
    assert max(q['date'] for q in train)<min(q['date'] for q in test)
    rng=random.Random(5110)
    pairs=list(zip(*(rng.sample([x for x in train if tied(x)==v],80) for v in (False,True))))
    allrows={arm:[] for arm in 'RMHJ'}
    for i,pair in enumerate(pairs):
        for arm,bit in dict(R=rng.randrange(2),M=i%2,H=0,J=1).items():
            for j,r in enumerate(pair):
                for side in range(2):
                    for word in range(2):
                        allrows[arm].append(example(r,side,word,bit^j^word))
    def bag(rows):
        return sorted((q['text'].splitlines()[0],q['text'].splitlines()[1],q['team'],q['value'])for q in rows)
    for arm,b in allrows.items():
        assert len(b)==640
        for j in range(0,640,16):assert bag(b[j:j+16])==bag(allrows['R'][j:j+16])
        assert all({k:v for k,v in q.items() if k not in ('text','swap')}=={k:v for k,v in p.items() if k not in ('text','swap')}for q,p in zip(b,allrows['R']))
        assert set(Counter((x['word'],x['team'],x['swap'])for x in b).values())=={80}
        cells=Counter((x['word'],x['team'],x['swap']) for x in b if not x['tie'])
        if arm=='M':assert len(cells)==8 and set(cells.values())=={40}
        if arm in 'HJ':assert len(cells)==4 and set(cells.values())=={80}
    held=[example(q,t,k,s) for q in test for t in range(2) for k in range(2) for s in range(2)]
    assert len(held)==3040 and sum(not q['tie'] for q in held)==2384
    return allrows,held
if __name__=='__main__':
    b,e=make()
    print(len(e),e[0],e[1])
    for arm,t in b.items():print(arm,Counter((q['word'],q['swap'])for q in t if not q['tie']))
