"""Portable launcher. Load a local Qwen base checkpoint and save to a new archive."""
import argparse, gzip, hashlib, json, platform, time, zipfile
from pathlib import Path
import torch, transformers
import kernels as k
from next36data import check36, ev, fmt

ROOT=Path(__file__).resolve().parent

def manifest(size):
    with zipfile.ZipFile(ROOT/(size+'.zip')) as src:
        return json.loads(src.read('end.json'))['spec'],json.loads(src.read('model.json'))

def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def run(size,weights,dest):
    start=time.monotonic()
    spec,model=manifest(size)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/(size+'.zip')
    if path.exists():
        raise FileExistsError(path)
    for name,h in model['hashes'].items():
        if checksum(weights/name)!=h:
            raise ValueError('Model file mismatch: '+name)
    model.update(transformers=transformers.__version__,torch=torch.__version__,python=platform.python_version(),
                 numpy=k.np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    k.seed_all(spec['seed'])
    tk=transformers.AutoTokenizer.from_pretrained(weights,local_files_only=True)
    if tk.pad_token_id is None:
        tk.pad_token=tk.eos_token
    net=transformers.AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    engine=k.Engine(net)
    bank=engine.init([spec['seed']],8)
    data=check36(spec['data'])
    items=ev(spec['data'])
    def bag(rows):
        ids=[k.eng(tk,t['text']) for t in rows]
        return sorted(sum(ids,[])),list(map(len,ids)),[t['value'] for t in rows]
    for arm in data:
        for j in range(0,640,16):
            assert bag(data[arm][j:j+16])==bag(data['H'+arm[1]][j:j+16])
    with zipfile.ZipFile(path,'x',compression=8) as dst:
        dst.writestr('model.json',json.dumps(model))
        dst.writestr('bank.json',json.dumps(bank))
        pick={a:[i for i,row in enumerate(rows) if row['swap']] for a,rows in data.items()}
        dst.writestr('layout.json',json.dumps(dict(ev=items,digits=k.digitids(tk),pick=pick)))
        for arm in spec['arms']:
            print('Training',size,arm,flush=True)
            h=k.train_big(engine,net,tk,data[arm],spec,float('inf'))
            res={v:k.test(net,tk,[fmt(q,v) for q in items]) for v in (0,2,7)}
            dst.writestr(arm+'.gz',gzip.compress(json.dumps(dict(hist=h,res=res)).encode()))
        dst.writestr('end.json',json.dumps(dict(ok=True,spec=spec,seconds=time.monotonic()-start)))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size',choices=['1.5B','7B'])
    parser.add_argument('weights',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    run(args.size,args.weights,args.dest)
