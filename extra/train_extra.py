from pathlib import Path
import sys,json,gzip,time,platform
base=Path(__file__).resolve().parent
ext=base.parent/'extension'
sys.path.insert(0,str(ext))
import run as source
from run import k,torch,transformers,sha,save,check36,ev,fmt
def go(weights,output,tasks):
    output.mkdir(parents=True,exist_ok=True)
    assert __debug__ and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    hashes=json.loads((ext/'1.5B.json').read_bytes())
    for key,v in hashes.items():assert sha(weights/key)==v,key
    tok=weights
    if transformers.__version__=='4.57.2':
        import shutil
        tok=output/'tokenizer'
        tok.mkdir(exist_ok=True)
        for key in ['tokenizer.json','tokenizer_config.json','merges.txt','vocab.json']:
            if not (tok/key).exists():shutil.copyfile(weights/key,tok/key)
            assert sha(tok/key)==hashes[key]
    k.seed_all(20519)
    tk=transformers.Qwen2TokenizerFast.from_pretrained(tok,local_files_only=True)
    if tk.pad_token_id is None:tk.pad_token=tk.eos_token
    assert k.digitids(tk)==list(range(15,25))
    net=transformers.AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    engine=k.Engine(net)
    log=dict(torch=torch.__version__,python=platform.python_version(),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),numpy=k.np.__version__,cuda=torch.version.cuda,hashes=hashes,script=sha(Path(__file__)),kernels=sha(ext/'kernels.py'))
    print('Loaded',log['gpu'],flush=True)
    for label,sd,seed,rate,dft,train in tasks:
        path=output/(label+'.gz')
        cfg=dict(seed=seed,rate=rate,epochs=12,dft=dft,data=sd,label=label)
        if path.exists():
            prev=json.loads(gzip.decompress(path.read_bytes()))
            assert prev['spec']==cfg and prev['env']['script']==log['script']
            continue
        assert len(train)==640
        items=[x for x in ev(sd) if x['new']]
        assert len(items)==240
        bank=engine.init([seed],8)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        print('start',label,flush=True)
        hist=k.train_big(engine,net,tk,train,cfg,float('inf'))
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        result={i:k.test(net,tk,[fmt(q,i) for q in items]) for i in (0,2)}
        save(path,dict(env=log,spec=cfg,bank=bank,hist=hist,field=result,train_seconds=elapsed,peak=peak,total=time.perf_counter()-start))
        print('saved',label,hist[-1]['hits'],round(elapsed,2),peak,flush=True)
if __name__=='__main__':
    x=check36(8899)['R0']
    tasks=[(f'D{rate}_{seed}',8899,seed,rate,True,x) for seed in [20519,20520]for rate in ([100,400]if seed==20519 else [400,100])]
    go(Path(sys.argv[1]),Path(sys.argv[2]),tasks)
