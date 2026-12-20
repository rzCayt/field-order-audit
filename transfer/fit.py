from design import *
import gzip,json,platform,time
from run import k,torch,transformers,sha,save
ext=root.parent/'extension'
def fit(net,engine,tk,b,items,cfg):
    engine.clear()
    k.seed_all(cfg['seed'])
    a=[dict(p=k.eng(tk,t['text']),y=k.eng(tk,str(t['value']))+[tk.eos_token_id])for t in b]
    ps=engine.trainarms([0],trainA=True)
    opt=k.makeopt(ps,cfg['rate']*1e-6)
    log=[];fields={};seconds=0.
    for i in range(1,cfg['epochs']+1):
        torch.cuda.synchronize()
        start=time.perf_counter()
        trace=[]
        for j in range(0,len(a),16):
            opt.zero_grad(set_to_none=True)
            loss,c=k.batchloss(net,a[j:j+16],tk.pad_token_id,cfg['dft'])
            assert torch.isfinite(loss)
            loss.backward()
            g=k.norm([t.grad for t in ps])
            opt.step()
            trace.append(c+[float(g)])
        m=dict(epoch=i,log=trace)
        if i in (2,6,12,24):
            z=k.scan(net,tk,[q['text'] for q in b],32)
            m['length_probe']=k.emit(net,tk,[q['text'] for q in b[:32]],1,241,5)
            m['gold']=[[int(k.np.argmax(p[:10])),p[int(q['value'])],int(p[10])] for q,p in zip(b,z)]
            m['hits']=sum(int(q['value'])==v[0] for q,v in zip(b,m['gold']))
            m['hash']=k.state(engine)
            print('fit',i,m['hits'],m['hash'][:9],flush=True)
        log.append(m)
        torch.cuda.synchronize()
        seconds+=time.perf_counter()-start
        if i in (12,24):
            fields[i]={j:k.test(net,tk,[fmt(q,j)for q in items]) for j in (0,2)}
    return log,fields,seconds
def go(weights,output):
    output.mkdir(parents=True,exist_ok=True)
    assert __debug__ and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    hashes=json.loads((ext/'7B.json').read_bytes())
    for key,v in hashes.items():assert sha(weights/key)==v,key
    k.seed_all(20519)
    tk=transformers.Qwen2TokenizerFast.from_pretrained(weights,local_files_only=True)
    if tk.pad_token_id is None:tk.pad_token=tk.eos_token
    assert k.digitids(tk)==list(range(15,25))
    net=transformers.AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    engine=k.Engine(net)
    log=dict(model='Qwen2.5-7B',torch=torch.__version__,python=platform.python_version(),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),numpy=k.np.__version__,cuda=torch.version.cuda,hashes=hashes,script=sha(Path(__file__)),design=sha(root/'design.py'),kernels=sha(ext/'kernels.py'))
    print('Loaded',log['gpu'],flush=True)
    for cfg in jobs():
        label=cfg['label']
        path=output/(label+'.gz')
        if path.exists():
            prev=json.loads(gzip.decompress(path.read_bytes()))
            assert prev['spec']==cfg and prev['env']==log
            continue
        train,items=records(cfg)
        bank=engine.init([cfg['seed']],8)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        print('start',label,flush=True)
        hist,fields,elapsed=fit(net,engine,tk,train,items,cfg)
        peak=torch.cuda.max_memory_allocated()
        save(path,dict(env=log,spec=cfg,bank=bank,hist=hist,fields=fields,train_seconds=elapsed,peak=peak,total=time.perf_counter()-start))
        print('saved',label,hist[-1]['hits'],round(elapsed,2),peak,flush=True)
if __name__=='__main__':go(Path(sys.argv[1]),Path(sys.argv[2]))
