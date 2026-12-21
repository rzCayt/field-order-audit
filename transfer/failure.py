"""Post hoc localization of the earlier 8900 B failure and the bundled rewrite.
Use the test oracle only for scoring. Comparisons use identical records.
"""
import sys,gzip,json,statistics
from pathlib import Path
from collections import Counter
from design import ev,inputs
home=Path(__file__).resolve().parent
def load(f): return json.loads(gzip.decompress(f.read_bytes()))
def label(q): return str(((q['x'],q['y'])[q['i']%2]+q['op'])%10)
def foil(q): return str(((q['x'],q['y'])[1-q['i']%2]+q['op'])%10)
def case():
    qlist=[q for q in ev(8900) if q['new']]
    for arm in ('R0','M0'):
        support=Counter((q['tag'],q['swap'])for q in inputs(8900)[arm] if q['cross'] and q['x']!=q['y'])
        f=load(home/'raw'/f'S8900_20520_{arm}.gz')['fields']['12']
        tags=Counter();op=Counter();sides=Counter();sup=Counter();same=0
        for i,q in enumerate(qlist):
            t=[f[k]['text'][i][0]for k in ('0','2')]
            same+=t[0]==t[1]!=label(q)
            for j,a in enumerate(t):
                if a==label(q):continue
                assert a==foil(q)
                tags[q['tag']]+=1;op[q['op']]+=1;sides[j]+=1
                sup[support[q['tag'],j]]+=1
        print('8900 B',arm,'foil errors by name',sorted(tags.items()),'by op',sorted(op.items()),'by order',sorted(sides.items()),'by support count',sorted(sup.items()),'both wrong',same)
def transfer():
    for folder in ['local15','cloud7']:
        for arm in ['R0','M0','D0','H0']:
            lens=[];counts=Counter()
            for seed in (20519,20520):
                rec=load(home.parent/folder/f'{seed}_{arm}.gz')
                lens.extend(n-end for text,n,end in rec['code']['samples'])
                f=rec['field']
                for i,q in enumerate(ev(8899)):
                    if not q['new']:continue
                    ref=f['2']['text'][i][0];a=f['7']['text'][i][0]
                    counts['same_order_correct']+=ref==label(q)
                    counts['rewrite_exact']+=a==label(q)
                    counts['rewrite_foil']+=a==foil(q)
                    counts['rewrite_other']+=a not in (label(q),foil(q))
                    counts['first']+=a==str((q['y']+q['op'])%10)
                    counts['second']+=a==str((q['x']+q['op'])%10)
            assert len(lens)==512
            print(folder,arm,'avg sampled tokens excluding EOS',round(statistics.mean(lens),3),'rewrite /480',dict(counts))
if __name__=='__main__':
    case()
    transfer()
