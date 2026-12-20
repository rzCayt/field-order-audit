import numpy as np
import math, random, time, hashlib, torch
from torch import nn
import torch.nn.functional as F
C="cuda"
report=print


def tensor(a):return torch.as_tensor(a,device=C)

PROJ=['q_proj','k_proj','v_proj','o_proj']

class Slot(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.in_features=base.in_features;self.out_features=base.out_features
        self.register_buffer('bank',None)
        self.register_parameter('a',None);self.register_parameter('b',None)
        self.mode='off'
    def disable(self):
        self.mode='off';self.a=None;self.b=None
    def score(self,n):
        # All B are 0. A wider projection concatenates independent students.
        self.disable();self.mode='score'
        self.b=nn.Parameter(torch.zeros(n,self.out_features,self.bank.shape[0]*self.bank.shape[1],device='cuda'))
    def trainarms(self,indices,rot,trainA):
        self.disable();self.mode='arms'
        sel=self.bank[indices]
        if rot is not None:
            sel=torch.bmm(rot,sel)
        self.a=nn.Parameter(sel.contiguous(),requires_grad=trainA)
        self.b=nn.Parameter(torch.zeros(sel.size(0),self.out_features,sel.size(1),device='cuda'))
    def forward(self,x):
        y=self.base(x)
        if self.mode=='off':return y
        if self.mode=='score':
            # One B per pair produces exact per-pair gradients; the two sides share B.
            k=x.size(0)//2
            assert x.size(0)==k*2 and k<=self.b.size(0)
            u=nn.functional.linear(x.float(),self.bank.flatten(0,1)).reshape(k,-1,self.b.size(-1))
            r=torch.bmm(u,self.b[:k].transpose(1,2))
        else:
            g=self.b.size(0)
            z=x.reshape(g,-1,x.size(-1)).float()
            u=torch.bmm(z,self.a.transpose(1,2))
            r=torch.bmm(u,self.b.transpose(1,2))
        return y+r.reshape_as(y).to(y.dtype)

class Engine:
    def __init__(self,net,kinds=None,layers=None,scale=1.):
        self.net=net.eval();self.net.requires_grad_(False)
        self.slots=[];self.names=[]
        for i,layer in enumerate(net.model.layers):
            if layers is not None and i not in layers:continue
            block=layer.self_attn
            for nm in (kinds or PROJ):
                base=getattr(block,nm);assert isinstance(base,nn.Linear)
                slot=Slot(base)
                setattr(block,nm,slot)
                self.names.append((i,nm));self.slots.append(slot)
        assert self.slots and scale==1.
    def clear(self):
        for m in self.slots:m.disable()
    def init(self,seeds,r=8,law='haar'):
        self.clear();self.seeds=seeds;self.S=len(seeds);self.R=r
        gen=[torch.Generator(device='cpu').manual_seed(int(seed)) for seed in seeds]
        for slot in self.slots:
            d=slot.in_features
            def one(g):
                z=torch.randn(d,r,generator=g,dtype=torch.float64)
                q,r0=torch.linalg.qr(z,mode='reduced')
                return (q*torch.sign(r0.diagonal())).T.float()
            assert law=='haar'
            slot.bank=torch.stack([one(g) for g in gen]).contiguous().cuda()
        self.d=sum(m.out_features*r for m in self.slots)
        return self.certificate()
    def certificate(self):
        err=torch.stack([(m.bank@m.bank.transpose(-1,-2)-torch.eye(self.R,device='cuda')).abs().max() for m in self.slots]).max().item()
        assert err<3e-5,err
        hh=[hashlib.sha256() for _ in self.seeds]
        for m in self.slots:
            for x,h in zip(m.bank.cpu().numpy(),hh):h.update(x.tobytes())
        return dict(seeds=self.seeds,r=self.R,D=self.d,layers=self.names,
          sha=[h.hexdigest() for h in hh],orthogonality=err)
    def score(self,k):
        self.clear();self.K=k
        for m in self.slots:m.score(k)
    def trainarms(self,indices,rotate=False,trainA=False):
        self.clear();self.G=len(indices)
        mat=None
        if rotate:
            gg=torch.Generator().manual_seed(733)
            raw=torch.randn(self.G,self.R,self.R,generator=gg,dtype=torch.float64)
            mat=torch.linalg.qr(raw).Q.float().cuda()
        for m in self.slots:m.trainarms(indices,mat,trainA)
        self.rot=mat
        return [x for x in self.net.parameters() if x.requires_grad]

def state(e):
    h=hashlib.sha256()
    for a in e.net.parameters():
        if a.requires_grad:h.update(a.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def norm(v):
    return torch.stack([x.detach().norm().square() for x in v]).sum().sqrt()

def makeopt(ps,lr):
    return torch.optim.AdamW(ps,lr=lr,weight_decay=0.,betas=(.9,.999),eps=1e-8,foreach=True)

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)

def eng(t,s):return t.encode(s,add_special_tokens=False)

def digitids(tk):
    a=[eng(tk,str(i))for i in range(10)]
    assert all(len(v)==1 for v in a)
    return [s[0]for s in a]

def tovec(z,seq):
    return torch.as_tensor(seq,device=z)

def batchloss(net,b,pad,dft,device='cuda'):
    a=[r['p']+r['y']for r in b];n=max(map(len,a))
    ids=tovec(device,[v+[pad]*(n-len(v))for v in a])
    p=torch.arange(n,device=device)[None,:];length=tovec(device,list(map(len,a)))[:,None]
    valid=p<length
    keep=(p>=tovec(device,[len(x['p'])-1 for x in b])[:,None])&(p<length-1)
    h=net.model(input_ids=ids,attention_mask=valid.long(),position_ids=p.expand_as(ids),use_cache=False).last_hidden_state
    logits=net.lm_head(h[keep]).float()
    ce=F.cross_entropy(logits,ids.roll(-1,1)[keep],reduction='none')
    coef=torch.exp(-ce.detach()) if dft else torch.ones_like(ce)
    with torch.no_grad():
        l=logits.log_softmax(1);entropy=-(l.exp()*l).sum(1).mean()
    return (ce*coef).mean(),[float(ce.detach().mean()),float(entropy),float(coef.mean()),len(ce)]

@torch.inference_mode()
def scan(net,tk,strings,bs):
    z=digitids(tk);out=[]
    for j in range(0,len(strings),bs):
        t=[eng(tk,s)for s in strings[j:j+bs]]
        n=max(map(len,t));assert n<450
        v=tensor([q+[tk.pad_token_id]*(n-len(q))for q in t])
        length=tensor(list(map(len,t)))
        pos=torch.arange(n,device=C)[None,:].expand_as(v)
        h=net.model(input_ids=v,attention_mask=(pos<length[:,None]).long(),position_ids=pos,use_cache=False).last_hidden_state
        a=net.lm_head(h[torch.arange(len(t),device=C),length-1]).float()
        l=a.log_softmax(1)
        out+=torch.cat([l[:,z],l.argmax(1,keepdim=True).float(),-(l*l.exp()).sum(1,keepdim=True)],1).cpu().tolist()
    return out

@torch.inference_mode()
def emit(net,tk,x,n,seed,steps=48):
    out=[];seed_all(seed)
    bs=16//n
    for j in range(0,len(x),bs):
        q=x[j:j+bs];b=[eng(tk,t)for t in q];m=max(map(len,b))
        inp=tensor([[tk.pad_token_id]*(m-len(t))+t for t in b])
        mask=(torch.arange(m,device=C)[None,:]>=m-tensor(list(map(len,b)))[:,None]).long()
        data=net.generate(input_ids=inp,attention_mask=mask,max_new_tokens=steps,do_sample=n>1,num_beams=1,num_return_sequences=n,
            temperature=.7 if n>1 else None,top_p=.95 if n>1 else None,top_k=0 if n>1 else None,pad_token_id=tk.pad_token_id,eos_token_id=tk.eos_token_id)
        for y in data[:,m:].tolist():
            end=tk.eos_token_id in y;v=y[:y.index(tk.eos_token_id)] if end else y
            out.append([tk.decode(v),len(v)+int(end),int(end)])
    return out

def test(net,tk,ts):
    z=scan(net,tk,ts,32);t=emit(net,tk,ts,1,241,5)
    return dict(text=t,arg=[int(np.argmax(v[:10]))for v in z],top=[int(v[10])for v in z],lp=[[round(x,3)for x in v[:10]]for v in z])

def train_big(e,net,tk,b,spec,lim,epochs=None):
    e.clear();seed_all(spec['seed'])
    a=[dict(p=eng(tk,t['text']),y=eng(tk,str(t['value']))+[tk.eos_token_id])for t in b]
    ps=e.trainarms([0],trainA=True);opt=makeopt(ps,spec['rate']*1e-6)
    log=[];ep=epochs or spec['epochs']
    for i in range(ep):
        if time.time()>lim-16:raise TimeoutError('training budget')
        trace=[]
        for j in range(0,len(a),16):
            opt.zero_grad(set_to_none=True)
            loss,c=batchloss(net,a[j:j+16],tk.pad_token_id,spec['dft'])
            assert torch.isfinite(loss);loss.backward();g=norm([t.grad for t in ps]);opt.step()
            trace.append(c+[float(g)])
        m=dict(epoch=i+1,log=trace)
        if i+1 in [2,6,ep]:
            z=scan(net,tk,[q['text'] for q in b],32)
            m['length_probe']=emit(net,tk,[q['text'] for q in b[:32]],1,241,5)
            m['hits']=sum(int(int(q['value'])==int(np.argmax(p[:10])))for q,p in zip(b,z))
            m['hash']=state(e)
            report('fit',i+1,m['hits'],m['hash'][:9])
        log.append(m)
    return log
