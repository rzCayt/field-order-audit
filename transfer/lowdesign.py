from design import *
import random,json,hashlib
from season import example,tied
def jobs():
    rng=random.Random(5110)
    for sd in range(8904,8916):
        for seed in [20519,20520]:
            order=list('RMD')
            rng.shuffle(order)
            for a in order:
                yield dict(label=f'{a}_{sd}_{seed}',data=sd,seed=seed,rate=25,epochs=12,arm='M0' if a=='M' else 'R0',dft=a=='D')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def tables():
    p=root/'real/questions.json'
    assert digest(p)=='584f8a28c255db3fa4023745c517941301d40e736153bc8e93cfb946a3defdf4'
    qs=json.loads(p.read_bytes())
    assert len(qs)==len({q['table'] for q in qs})==96
    assert all('answer' not in q for q in qs)
    return qs
def fixtures():
    p=root.parent/'matches/2024-25.json'
    assert digest(p)=='c3d18f552d83382cd4b6b21127adbbfe38e7f8618ddc979fb5404f2df07d0a75'
    m=json.loads(p.read_bytes())['matches']
    rows=[x for x in m if not tied(x)]
    assert len(m)==380 and len(rows)==287
    return rows
def external():
    wt=[]
    for q in tables():
        for side in (0,1):
            title='\n'.join(' | '.join(v[::-1]if side else v) for v in q['rows'])
            wt.append('Read the table. Answer the question with one digit.\n'+title+'\nQuestion: '+q['question']+'\nDigit:\n')
    fb=[example(r,t,0,s)['text']for r in fixtures()for t in (0,1)for s in (0,1)]
    assert len(wt)==192 and len(fb)==1148
    return {'tables':wt,'games':fb}
