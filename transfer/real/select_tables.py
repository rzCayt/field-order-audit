import sys,json,hashlib,random,csv,re,shutil
from pathlib import Path
from tokenizers import Tokenizer
here=Path(__file__).resolve().parent
base=here.parents[1]
dest=Path(sys.argv[3])
dest.mkdir(exist_ok=False,parents=True)
file=Path(sys.argv[2])/'tokenizer.json'
assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((base/'extension/7B.json').read_bytes())['tokenizer.json']
tok=Tokenizer.from_file(str(file))
def sha(raw):return hashlib.sha256(raw).hexdigest()
src=(Path(sys.argv[1])/'data/pristine-unseen-tables.tsv').read_bytes()
assert sha(src)=='df232f69e78e5b7b61b9aa62efcaa01c75697a7411fd80348cf55107ad9fbdcd'
rows=list(csv.DictReader(src.decode().splitlines(),delimiter='\t',quoting=csv.QUOTE_NONE))
rows.sort(key=lambda x:sha(('5110:'+x['id']).encode()))
chosen=[];tables=set()
for q in rows:
    c=q['context']
    if c in tables or not re.fullmatch('[0-9]',q['targetValue']):continue
    if re.search(r'\b(left|right|column|columns|leftmost|rightmost)\b',q['utterance'],re.I):continue
    tab=(Path(sys.argv[1])/c).with_suffix('.tsv').read_bytes()
    m=[s.split('\t')for s in tab.decode().splitlines()]
    if len(m)<4 or len(m[0])<3 or any(len(v)!=len(m[0])for v in m):continue
    prompts=[]
    for reverse in (False,True):
        title='\n'.join(' | '.join(v[::-1]if reverse else v) for v in m)
        prompts.append('Read the table. Answer the question with one digit.\n'+title+'\nQuestion: '+q['utterance']+'\nDigit:\n')
    sizes=[len(tok.encode(x,add_special_tokens=False).ids)for x in prompts]
    if max(sizes)>384:continue
    tables.add(c)
    chosen.append(dict(id=q['id'],table=c,question=q['utterance'],rows=m,answer=q['targetValue'],tokens=sizes,source_hash=sha(tab)))
print('eligible',len(chosen))
assert len(chosen)>=96
chosen=chosen[:96]
print('rows',len(chosen),sum(max(x['tokens']) for x in chosen),max(max(x['tokens'])for x in chosen))
for d in chosen[:3]:print(d['id'],d['question'])
for path,rows in [('questions.json',[{k:v for k,v in x.items() if k!='answer'} for x in chosen]),('answers.json',{x['id']:x['answer'] for x in chosen})]:
    (dest/path).write_text(json.dumps(rows,ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')
shutil.copyfile(Path(sys.argv[1])/'LICENSE',dest/'LICENSE')
