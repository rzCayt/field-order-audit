import paired27v2 as r
import itertools,random,collections
def fmt(q,k):
    x,y,tag,t=[q[z]for z in ['x','y','tag','op']]
    a=k&1 if k<8 else k==15
    swap=k&2 if k<8 else k in (10,11,15,16)
    tail=k&4 if k<8 else k in (9,11)
    names='Y or X' if k in (12,15,16) else 'X or Y'
    word='Rule' if k==13 else 'Policy'
    p=f'{word} {tag} selects {names}.'
    s=['Copy the selected digit.','Add one to the selected digit modulo 10.'][t]
    if a:s=['Report the chosen number.','Give the successor of the chosen number, wrapping 9 to 0.'][t]
    if k==14:s=['Return the selected digit.','Increment the selected digit modulo 10.'][t]
    v=f'Y={y}, X={x}' if swap else f'X={x}, Y={y}'
    if k in range(8,12):return ('\n'.join([s,v,p]if tail else[p,s,v]))+'\nDigit:\n'
    return (s+'\n'+v+'. '+p if tail else p+' '+s+'\n'+v)+'\nDigit:\n'
def verify():
    for q in r.validation(8811):
        for a in (0,1):
            assert fmt(q,7*a)==r.prompt(q['tag'],q['x'],q['y'],q['op'],a)
    return True
