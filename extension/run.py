import argparse,sys,time,hashlib,json,gzip,platform,os,inspect
from pathlib import Path
import torch,transformers
import kernels as k
from next36data import check36,ev,fmt
ROOT=Path(__file__).resolve().parent
def save(path,obj):
    with path.open('xb') as f:f.write(gzip.compress(json.dumps(obj,allow_nan=False,separators=(',',':')).encode(),mtime=0))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def run(args):
    weights=Path(args.weights)
    output=Path(args.dest)
    output.mkdir(parents=True,exist_ok=True)
    size=args.size
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    log=dict(model='Qwen2.5-'+size,device=torch.cuda.get_device_name(),python=platform.python_version(),
             torch=torch.__version__,transformers=transformers.__version__,numpy=k.np.__version__,cuda=torch.version.cuda,
             files={p.name:sha(p) for p in ROOT.iterdir() if p.suffix in ['.py','.json','.md'] and p.name not in ('grade.py','limited.py')})
    print('env',log['device'],log['model'],flush=True)
    hashes=json.loads((ROOT/(size+'.json')).read_bytes())
    for name,dig in hashes.items():
        if sha(weights/name)!=dig:raise ValueError('incorrect model file '+name)
    log['hashes']=hashes
    prompts=json.loads((ROOT/'prompts.json').read_bytes())
    train=check36(8899)
    items=ev(8899)
    k.seed_all(20519)
    # Transformers 4.57.2 reads config.json as a dict and tries _config.model_type.
    # Use the same verified tokenizer files in a separate directory on that version.
    tokdir=weights
    if transformers.__version__=='4.57.2':
        import shutil
        tokdir=output/'tokenizer'
        tokdir.mkdir(exist_ok=True)
        for key in ['tokenizer.json','tokenizer_config.json','merges.txt','vocab.json']:
            if not (tokdir/key).exists():shutil.copyfile(weights/key,tokdir/key)
            assert sha(tokdir/key)==hashes[key]
    tk=transformers.Qwen2TokenizerFast.from_pretrained(tokdir,local_files_only=True)
    assert k.digitids(tk)==list(range(15,25))
    if tk.pad_token_id is None:tk.pad_token=tk.eos_token
    net=transformers.AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    eng=k.Engine(net)
    def bag(seq):
        ids=[k.eng(tk,t['text']) for t in seq]
        return sorted(sum(ids,[])),list(map(len,ids)),[q['value'] for q in seq]
    for arm in ('M0','R0'):
        for j in range(0,640,16):
            assert bag(train[arm][j:j+16])==bag(train['H0'][j:j+16])
    log['digits']=k.digitids(tk)
    def code():
        ts=[q['question'] for q in prompts]
        return dict(ids=[q['id'] for q in prompts],greedy=k.emit(net,tk,ts,1,41103,48),samples=k.emit(net,tk,ts,8,41103,48))
    if not (output/'base.gz').exists():
        start=time.time()
        raw=code()
        save(output/'base.gz',dict(env=log,code=raw,elapsed=time.time()-start))
        print('base',round(time.time()-start,1),flush=True)
    for seed in [20519,20520]:
        bank=eng.init([seed],8)
        for name in (['R0','D0','M0','H0'] if seed==20519 else ['H0','M0','D0','R0']):
            path=output/(str(seed)+'_'+name+'.gz')
            if path.exists():
                prev=json.loads(gzip.decompress(path.read_bytes()))
                assert prev['env']['files']==log['files'] and prev['bank']['sha']==bank['sha']
                continue
            arm='R0' if name=='D0' else name
            print('start',seed,name,flush=True)
            spec=dict(seed=seed,rate=200,epochs=12,dft=name=='D0',arm=arm,method=name)
            eng.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            hist=k.train_big(eng,net,tk,train[arm],spec,float('inf'))
            torch.cuda.synchronize()
            secs=time.perf_counter()-t
            peak=torch.cuda.max_memory_allocated()
            print('fit complete',seed,name,round(secs,2),peak,flush=True)
            field={i:k.test(net,tk,[fmt(row,i) for row in items]) for i in (0,2,7)}
            more=code()
            save(path,dict(spec=spec,env=log,bank=bank,hist=hist,field=field,code=more,seconds=secs,
                           total=time.perf_counter()-t,peak=peak,peak_all=torch.cuda.max_memory_allocated()))
            print('saved',path.name,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('size',choices=['1.5B','7B'])
    parser.add_argument('weights')
    parser.add_argument('dest')
    run(parser.parse_args())
