"""Complete the 2 x 2 replication block after review.
Rerun both replication draws at A, holding the earlier 8902 and 8903 assignments
fixed. No further configuration or model selection. Report all four matched
gains by data seed and initialization, including ties or reversals. This is a
post hoc sensitivity test on existing tasks and pre-existing assignment draws.
"""
from pathlib import Path
from sparse_data import inputs
from train_extra import go
import sys
if __name__=='__main__':
    tasks=[]
    for sd in (8902,8903):
        data=inputs(sd)
        for arm in (['R0','M0'] if sd==8902 else ['M0','R0']):
            tasks.append((f'C{sd}_{arm}',sd,20519,200,False,data[arm]))
    go(Path(sys.argv[1]),Path(sys.argv[2]),tasks)
