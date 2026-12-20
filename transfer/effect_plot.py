"""Draw the paired gains for all 12 fresh draws (optional matplotlib dependency)."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parent
def draw(data,path):
    pairs=data['pairs']
    dd=data['differences']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
        'axes.spines.right':False,'axes.spines.top':False,'axes.spines.bottom':False,
        'axes.spines.left':False,'text.color':'#152c3a','ytick.color':'#253d4c','xtick.color':'#253d4c'})
    fig,ax=plt.subplots(figsize=(6.8,1.95))
    fig.subplots_adjust(left=.083,right=.985,top=.77,bottom=.145)
    x=list(range(len(dd)))
    lo=min([r[5]for r in pairs]+[0])
    hi=max([r[5]for r in pairs]+[0])
    pad=max((hi-lo)*.1,1)
    ax.set_ylim(lo-pad,hi+pad)
    ax.set_xlim(-.5,len(x)-.5)
    ax.axhline(0,color='#718393',lw=.9)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
    for i,d in enumerate(dd):
        ax.plot([i-.09,i+.09],[pairs[i*2][5],pairs[i*2+1][5]],color='#a1b3bc',lw=1.3,zorder=2)
    for off,c,marker,label in [(0,'#195e71','o','Init. A'),(1,'#b54222','^','Init. B')]:
        ax.scatter([i+(-.09 if not off else .09) for i in x],[v[5]for v in pairs[off::2]],color=c,marker=marker,s=28,label=label,zorder=4)
    ax.axhline(data['mean'],ls='--',color='#634f82',lw=1.15,label='Mean',zorder=2)
    ax.set_xticks(x,[str(r[0])for r in pairs[::2]])
    ax.tick_params(axis='both',length=0,labelsize=8.5)
    fig.text(.025,.89,'Additional correct calls per 480',weight='bold',size=10)
    fig.legend(ncol=3,loc='upper right',borderaxespad=.1,frameon=False,handlelength=1.7,columnspacing=1.0)
    fig.savefig(path)
if __name__=='__main__':draw(json.loads((root/'scores.json').read_bytes())['prospective'],sys.argv[1])
