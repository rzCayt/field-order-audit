"""Post-review field-only control. Cross DFT with even allocation at the original rate.
Keep the same R0 and M0 labels, A/B initializations and 480 steps. If even DFT
fits and matches even SFT on both seeds, the random DFT failure was sensitive
to assignment. If even DFT remains underfit, allocation alone was insufficient
at the tested rate. Treat any mixed result as seed-dependent. No code retest.
"""
from pathlib import Path
import sys
from train_extra import go,check36
if __name__=='__main__':
    rows=check36(8899)['M0']
    tasks=[(f'EvenDFT_{sd}',8899,sd,200,True,rows)for sd in (20519,20520)]
    go(Path(sys.argv[1]),Path(sys.argv[2]),tasks)
