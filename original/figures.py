"""Create vector figures from the archived generation and optimization traces."""
import gzip, json, zipfile, statistics as stats
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from replay import ROOT, score
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#93a4ac',
    'text.color':'#152c3a','ytick.color':'#253d4c','xtick.color':'#253d4c'})
rust,light,teal='#ad3f24','#f1af72','#226a77'
series={}
bars=[]
for size in ('7B','1.5B'):
    with zipfile.ZipFile(ROOT/(size+'.zip')) as z:
        digits=json.loads(z.read('layout.json'))['digits']
        pairs=[]
        for group in ('HJ','MP','R'):
            arms=[a+s for a in group for s in '01']
            curves=[json.loads(gzip.decompress(z.read(a+'.gz')))['hist'] for a in arms]
            for metric in (0,1):
                ys=[stats.mean(t[metric] for run in curves for t in run[i]['log']) for i in range(12)]
                series[size,group,metric]=ys
                print(size,group,metric,'first / last',ys[0],ys[-1])
            if group=='HJ':
                for a in arms:
                    rows=[x for x in score(z,a,digits) if x['new'] and x['k']!=7]
                    pairs.extend(zip(rows[::2],rows[1::2]))
        flips=[(x,y) for x,y in pairs if x['pred']!=y['pred']]
        high=sum(x['high'] and y['high'] for x,y in flips)
        bars.append((high,len(flips)-high,len(pairs)-len(flips)))
fig,ax=plt.subplots(figsize=(6.6,1.48))
for j,vals in enumerate(bars):
    left=0
    for n,c in zip(vals,[rust,light,teal]):
        ax.barh(1-j,n,left=left,height=.58,color=c)
        if n>100:ax.text(left+n/2,1-j,str(n),ha='center',va='center',color='white' if c!=light else '#172c38',weight='bold')
        left+=n
ax.set(xlim=(0,960),ylim=(-.61,1.46),yticks=[1,0],yticklabels=['7B','1.5B'],xticks=[])
ax.tick_params(length=0)
for s in ax.spines.values():s.set_visible(False)
ax.text(0,-.49,'14 + 63 flips',va='center',ha='left',fontsize=8)
ax.legend([Patch(color=c) for c in (rust,light,teal)],['Flip, both ≥99%','Other flip','Both correct'],ncol=3,loc='lower center',bbox_to_anchor=(.5,.99),frameon=False,fontsize=9)
fig.subplots_adjust(left=.08,right=.99,top=.74,bottom=.08)
fig.savefig('flips.pdf')
fig,axes=plt.subplots(1,2,figsize=(6.65,2.03))
for i,ax in enumerate(axes):
    for group,label,c,marker in zip(('HJ','MP','R'),('Concentrated','Even','Random'),[rust,teal,'#735896'],['o','s','^']):
        for size,style in [('7B','-'),('1.5B','--')]:
            ax.plot(range(1,13),series[size,group,i],color=c,ls=style,marker=marker,ms=2.7,lw=1.1,label=label if size=='7B' else None)
    ax.set_yscale('log')
    ax.set(xticks=[1,3,6,9,12],xlabel='Epoch')
    ax.set_title(['Cross-entropy loss (nats)','Predictive entropy (nats)'][i],fontsize=9.3,weight='bold')
    ax.grid(axis='y',alpha=.22)
    ax.tick_params(labelsize=8)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=8.5)
fig.subplots_adjust(top=.70,left=.085,right=.99,bottom=.23,wspace=.28)
fig.savefig('training.pdf')
