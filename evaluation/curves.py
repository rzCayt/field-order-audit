"""Overlay step-matched SFT and DFT trajectories from the supplement."""
import sys,gzip,json,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8.6,"axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#899ba3"})
def curves(folder,metric,name):
    return [[st.mean(z[metric]for z in h['log'])for h in json.loads(gzip.decompress((folder/f'{seed}_{name}.gz').read_bytes()))['hist']]for seed in [20519,20520]]
def graph(dirs):
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.32))
    for j,ax in enumerate(axes):
        for method,label,c,m in [('R0','Random SFT','#1f697c','o'),('D0','Random DFT','#ac381a','s'),('M0','Even SFT','#604c90','^'),('H0','Concentrated SFT','#b27e12','D')]:
            for i,folder in enumerate(dirs):
                runs=curves(folder,j,method)
                values=[st.mean(z) for z in zip(*runs)]
                ax.plot(range(1,13),values,color=c,marker=m,markersize=2.6,lw=1.15,linestyle=['-','--'][i],label=label if i==0 else None)
        ax.grid(axis='y',alpha=.22)
        ax.set_yscale("log")
        ax.set_xticks([1,3,6,9,12])
        ax.set_xlabel("Epoch",labelpad=1)
        ax.set_title(["Unweighted cross-entropy (nats)","Predictive entropy (nats)"][j],fontsize=9.2,weight="bold",pad=4)
    fig.subplots_adjust(left=.083,right=.99,wspace=.29,top=.75,bottom=.18)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=4,fontsize=8.2,columnspacing=1.3)
    fig.savefig('curves.pdf')
if __name__=='__main__':
    graph([Path(d)for d in sys.argv[1:]] or [Path(__file__).resolve().parents[1]/'local15'])
