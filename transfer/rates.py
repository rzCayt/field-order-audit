"""Additional paired rate control on the dense data."""
from design import *
def controls():
    for rate in (50,25):
        for seed in (20519,20520):
            for dft in ([True,False] if seed==20519 else [False,True]):
                yield dict(label=('D' if dft else 'R')+f'{rate}_{seed}',data=8899,seed=seed,arm='R0',rate=rate,dft=dft,epochs=12)
if __name__=='__main__':
    import fit
    fit.jobs=controls
    fit.go(Path(sys.argv[1]),Path(sys.argv[2]))
