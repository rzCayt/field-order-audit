from design import *
from season import make
def panels():
    for sd in range(8904,8916):
        for seed in (20519,20520):
            for a in (['R0','M0'] if (sd+seed)%2 else ['M0','R0']):
                yield dict(label=f'S{sd}_{seed}_{a}',data=sd,seed=seed,arm=a,rate=200,dft=False,epochs=12)
def sports():
    yield dict(label='base',data=5110,arm='base')
    for seed in (20519,20520):
        for a in ('RMHJ' if seed==20519 else 'JHMR'):
            yield dict(label=f'F{seed}_{a}',data=5110,seed=seed,arm=a,rate=200,dft=False,epochs=12)
def all_jobs():
    yield from panels()
    yield from sports()
if __name__=='__main__':
    for cfg in panels():records(cfg)
    make()
    assert len(list(all_jobs()))==57
    print('All inputs checked.')
