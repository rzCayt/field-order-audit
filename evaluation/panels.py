"""Regenerate Figure 2 from the archived steps. Run in a fresh destination."""
from pathlib import Path
from curves import curves,plt
from matplotlib.ticker import FixedLocator
def graph():
    home=Path(__file__).resolve().parents[1]
    fig,axes=plt.subplots(1,4,figsize=(7.05,2.1),sharey=True)
    for j,ax in enumerate(axes):
        size=['1.5B','7B'][j%2]
        for arm,label,c,m,ls in [('R0','Random SFT','#087a8d','o','-'),('M0','Even SFT','#694b98','s','--'),('H0','Concentrated SFT','#ae7205','^',':'),('D0','DFT','#b63817','D','-')]:
            vals=curves(home/('local15' if j%2==0 else 'cloud7'),j//2,arm)
            ax.fill_between(range(1,13),[min(z) for z in zip(*vals)],[max(z) for z in zip(*vals)],color=c,alpha=0.16,linewidth=0)
            ax.plot(range(1,13),[sum(pair)/2 for pair in zip(*vals)],color=c,label=label,lw=1.16,marker=m,markersize=2.7,ls=ls,markevery=(['R0','M0','H0','D0'].index(arm)%3,3))
        ax.set_yscale('log')
        ax.set_ylim(4e-6,5)
        ax.yaxis.set_major_locator(FixedLocator([1,1e-2,1e-4]))
        ax.set_xticks([1,4,8,12])
        ax.grid(axis='y',alpha=.25)
        ax.set_title(size+' '+['loss','entropy'][j//2],pad=4,weight='bold',fontsize=9.5)
        ax.tick_params(length=2,labelsize=8.5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,fontsize=9,columnspacing=1.35,handlelength=1.75)
    fig.subplots_adjust(left=.068,right=.99,top=.69,bottom=.225,wspace=.16)
    fig.text(.525,.014,'Epoch',ha='center',fontsize=9)
    fig.savefig('curves.pdf')
if __name__=='__main__':graph()
