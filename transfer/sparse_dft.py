"""Post-review, matched default-rate DFT plus four exploratory low-rate checks."""
from design import *
def runs():
    for rate,draws in [(200,range(8904,8916)),(25,(8905,8908,8911,8915))]:
        for sd in draws:
            for seed in (20519,20520):
                yield dict(label=f'D{rate}_{sd}_{seed}',data=sd,seed=seed,arm='R0',rate=rate,dft=True,epochs=12)
if __name__=='__main__':
    import fit
    fit.jobs=runs
    fit.go(Path(sys.argv[1]),Path(sys.argv[2]))
