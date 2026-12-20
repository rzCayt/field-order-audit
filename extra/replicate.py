from sparse_data import inputs
from train_extra import go
from pathlib import Path
import sys
if __name__=='__main__':
    tasks=[]
    for sd in (8902,8903):
        data=inputs(sd)
        for arm in (['R0','M0'] if sd==8902 else ['M0','R0']):
            tasks.append((f'S{sd}_{arm}',sd,20520,200,False,data[arm]))
    go(Path(sys.argv[1]),Path(sys.argv[2]),tasks)
