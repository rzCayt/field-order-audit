from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root.parent/'extra'),str(root.parent/'extension')]
from sparse_data import inputs
from next36data import check36,ev,fmt
def jobs():
    for sd in (8902,8903,8900,8901):
        for seed in (20519,20520):
            for a in (['R0','M0'] if (sd+seed)%2 else ['M0','R0']):
                yield dict(label=f'S{sd}_{seed}_{a}',data=sd,seed=seed,arm=a,rate=200,dft=False,epochs=12)
    for rate in (200,100,400):
        for seed in (20519,20520):
            yield dict(label=f'D{rate}_{seed}',data=8899,seed=seed,arm='R0',rate=rate,dft=True,epochs=24 if rate==200 else 12)
def records(cfg):
    sd=cfg['data']
    train=(check36(sd) if sd==8899 else inputs(sd))[cfg['arm']]
    items=[q for q in ev(sd) if q['new']]
    assert len(items)==240 and len(train)==640
    return train,items
