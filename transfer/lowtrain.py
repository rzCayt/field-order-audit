"""Reproduce the complete low-rate comparison. Each stored run is self-contained."""
from lowdesign import *
from fit import k,torch,transformers,ext,sha,save,fit,platform,time,json,gzip
def go(weights,out):
    assert __debug__ and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    hashes=json.loads((ext/'7B.json').read_bytes())
    for key,v in hashes.items():assert sha(weights/key)==v,key
    k.seed_all(20519)
    tk=transformers.Qwen2TokenizerFast.from_pretrained(weights,local_files_only=True)
    if tk.pad_token_id is None:tk.pad_token=tk.eos_token
    assert k.digitids(tk)==list(range(15,25))
    net=transformers.AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    engine=k.Engine(net)
    log=dict(model='Qwen2.5-7B',torch=torch.__version__,python=platform.python_version(),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),numpy=k.np.__version__,cuda=torch.version.cuda,hashes=hashes,script=sha(Path(__file__)),design=sha(root/'design.py'),kernels=sha(ext/'kernels.py'),files={n:sha(root/n) for n in ['fit.py','season.py','lowdesign.py','real/questions.json','../matches/2024-25.json','../extra/sparse_data.py']})
    print('Loaded',log['gpu'],flush=True)
    tasks=external()
    lengths=[len(k.eng(tk,text))for text in tasks['tables']]
    assert lengths==[n for row in tables()for n in row['tokens']]
    def probe(texts):
        order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
        rows=k.scan(net,tk,[texts[i]for i in order],16)
        a=[None]*len(texts)
        for i,z in zip(order,rows,strict=True):
            assert all(k.np.isfinite(z))
            a[i]=[int(k.np.argmax(z[:10])),int(z[10])]
        return a
    out.mkdir(exist_ok=True,parents=True)
    for cfg in [dict(label='base'),*jobs()]:
        label=cfg['label']
        path=out/(label+'.gz')
        if path.exists():
            prev=json.loads(gzip.decompress(path.read_bytes()))
            assert prev['spec']==cfg and prev['env']==log
            continue
        engine.clear()
        print('start',label,flush=True)
        bank=engine.init([cfg['seed']],8) if 'seed' in cfg else None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        hist=[];fields={};elapsed=0.;rewrites={}
        if bank:
            train,items=records(cfg)
            hist,fields,elapsed=fit(net,engine,tk,train,items,cfg)
            rewrites={j:probe([fmt(q,j)for q in items])for j in (3,6,7)}
        transfer={n:probe(ts)for n,ts in tasks.items()}
        peak=torch.cuda.max_memory_allocated()
        total=time.perf_counter()-start
        save(path,dict(env=log,spec=cfg,bank=bank,hist=hist,fields=fields,train_seconds=elapsed,peak=peak,total=total,external=transfer,rewrites=rewrites))
        print('saved',label,hist[-1]['hits']if hist else '-',round(total,2),peak,flush=True)
if __name__=='__main__':go(Path(sys.argv[1]),Path(sys.argv[2]))
