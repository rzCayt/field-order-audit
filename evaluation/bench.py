"""Build the 32 test bundles from the two official, pinned EvalPlus releases."""
from pathlib import Path
import hashlib,urllib.request,sys,os,json,ast,gzip
urls={
 'HumanEvalPlus.jsonl.gz':('https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz','272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101'),
 'MbppPlus.jsonl.gz':('https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz','af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63')}
def build(names,local=None):
    out={}
    for file,(url,digest) in urls.items():
        if local:
            data=(Path(local)/file).read_bytes()
        else:
            with urllib.request.urlopen(url,timeout=60)as response:data=response.read(3000000)
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Unexpected release: '+file)
        for line in gzip.decompress(data).splitlines():
            if not line.strip():continue
            q=json.loads(line)
            if q['task_id'] not in names:continue
            code=(q['prompt'] if file.startswith('Human') else '')+q['canonical_solution']
            fn=next(x for x in ast.parse(code).body if isinstance(x,ast.FunctionDef) and x.name==q['entry_point'])
            args=[a.arg for a in fn.args.args]
            inputs=q['base_input']+q['plus_input']
            out[q['task_id']]=dict(names=args,inputs=inputs,canonical=ast.unparse(fn),tolerance=q['atol'],n=len(inputs))
    assert set(names)==set(out) and sum(x['n']for x in out.values())==10044
    return {i:out[i] for i in names}
if __name__=='__main__':
    home=Path(__file__).resolve().parent
    ids=[q['id']for q in json.loads((home.parent/'extension/prompts.json').read_bytes())]
    data=build(ids,sys.argv[1] if len(sys.argv)>1 else None)
    with (home/'tests.json.gz').open('xb')as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
