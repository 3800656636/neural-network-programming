"""Independent V-JEPA last-block adaptation. Train only single-skill histories, fixed future teacher."""
from pathlib import Path
import time,json,hashlib
import numpy as np,torch
from torch.nn import functional as F
import h5py
from train import load,digest
from encode import batch,encoder
from prepare import project

def prefix_cache(net):
    # Caching only historical clips. Collect the untouched input to transformer block 12.
    context={}
    def grab(mod,args,kwargs):
        context["feature"]=args[0]
        context["kwargs"]=kwargs
    handle=net.blocks[-1].register_forward_pre_hook(grab,with_kwargs=True)
    entries=[[],[]]
    data=torch.empty((1150,576,768),device='cuda',dtype=torch.float16)
    rng=np.random.default_rng(778)
    pos=0
    for task in ('bowl','close'):
        with h5py.File(f'data/{task}.hdf5','r') as f:
            for i in range(45):
                with np.load(f'data/{task}_z/{i}.pca.npz') as d:
                    x=d['x'];a=d['a']
                train=i<40
                candidates=np.arange(len(a)-2)
                # Randomly sample one window per third to cover the entire trajectory.
                use=[int(rng.choice(z)) for z in np.array_split(candidates,3)] if train else candidates
                index=np.unique(np.asarray(use)[:,None]+np.arange(3))
                history={int(t):pos+j for j,t in enumerate(index)}
                frames=f[f'data/demo_{i}/obs/agentview_rgb'][:][4*index[:,None]+np.arange(2)][:,:,::-1]
                for k in range(0,len(index),8):
                    dense=batch(net,frames[k:k+8])
                    h=context.pop("feature")
                    data[pos:pos+len(h)].copy_(h)
                    pos+=len(h)
                for t in use:
                    entries[int(not train)].append(([history[t+j]for j in range(3)],a[t:t+3],x[t+3],x[t:t+3],task,i,int(t)))
                if i%10==0: print('cache',task,i,pos,flush=True)
    handle.remove()
    def bundle(block):
        return (*[torch.as_tensor(np.stack(col),device='cuda',dtype=(torch.long if n==0 else torch.float32))
                  for n,col in enumerate(list(zip(*block))[:4])], [(r[4],r[5],r[6])for r in block])
    assert torch.isfinite(data[:pos].view(-1)[::97]).all()
    print('cached',pos,'clips',context['kwargs'],flush=True)
    return data,context['kwargs'],bundle(entries[0]),bundle(entries[1])

def main():
    torch.manual_seed(704)
    torch.cuda.set_per_process_memory_fraction(2450e6 / torch.cuda.get_device_properties(0).total_memory)
    t=time.perf_counter()
    net=encoder()
    nsm=load(); sha=digest(nsm)
    stats=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
    data,kwargs,tr,va=prefix_cache(net)
    tail=net.blocks[-1].requires_grad_(True)
    norm=net.norms_block[-1]
    del net
    torch.cuda.empty_cache()
    initial=digest(tail)
    def predict(inds,a):
        h=data[inds.flatten()].float()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            hidden,_=tail(h,**kwargs)
            final=norm(hidden)
        pooled=F.avg_pool2d(final.float().transpose(1,2).reshape(-1,768,24,24),2).flatten(2).transpose(1,2)
        z=project(pooled.half().float(),stats).half().float().reshape(-1,3,144,128)
        return nsm(z,a)[0][:,-1],z
    @torch.no_grad()
    def evaluate(original=False):
        errors=[];drift=[];plain=[]
        inds,actions,future,z0,meta=va
        for s in range(0,len(inds),3):
            sl=slice(s,s+3)
            pred,z=predict(inds[sl],actions[sl])
            errors.extend((pred-future[sl]).square().mean((1,2)).cpu().tolist())
            drift.extend((z-z0[sl]).square().mean((1,2,3)).cpu().tolist())
            if original:
                base=nsm(z0[sl],actions[sl])[0][:,-1]
                plain.extend((base-future[sl]).square().mean((1,2)).cpu().tolist())
        ep={task+str(i):float(np.mean([v for v,key in zip(errors,meta)if key[:2]==(task,i)]))
            for task in ('bowl','close')for i in range(40,45)}
        return dict(mse=float(np.mean(errors)),mean_episode_mse=float(np.mean(list(ep.values()))),episodes=ep,
                    input_drift=float(np.mean(drift)),original_cache_mse=float(np.mean(plain)) if plain else None)
    baseline=evaluate(True)
    print('baseline',baseline,flush=True)
    assert abs(baseline['mse']-baseline['original_cache_mse']) <1.e-4
    params=sum(p.numel()for p in tail.parameters())
    report=dict(nsm=sha,original_block=initial,params=params,train_windows=len(tr[0]),validation_windows=len(va[0]),
                baseline=baseline,history=[],seed=704,train_index=tr[4],tasks=['bowl','close'],steps=240,lr=0.000003)
    def save():
        report['seconds']=round(time.perf_counter()-t,2)
        report['peak_MB']=torch.cuda.max_memory_allocated()/1e6
        Path('runs/adapt_vision.json').write_text(json.dumps(report,indent=2))
    save()
    opt=torch.optim.AdamW(tail.parameters(),lr=report['lr'],weight_decay=0.,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=report['steps'],eta_min=2e-7)
    best=float('inf')
    for step in range(1,report['steps']+1):
        ii=torch.randint(len(tr[0]),(3,),device='cuda')
        opt.zero_grad(set_to_none=True)
        pred,z=predict(tr[0][ii],tr[1][ii])
        loss=(pred-tr[2][ii]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tail.parameters(),.5)
        opt.step()
        sched.step()
        if step in [20,60,120,180,240]:
            score=evaluate()
            score.update(step=step,improvement_pct=(1-score['mse']/baseline['mse'])*100)
            report['history'].append(score)
            if score['mse']<best:
                best=score['mse'];report['selected']=score
                assert digest(tail)!=initial
                torch.save(dict(block=tail.state_dict(),nsm=sha,step=step,initial=initial,adapted=digest(tail)),'weights/adapt_vision.pt')
            save()
            print('step',step,'mse',score['mse'],'improvement',score['improvement_pct'],'peak MB',report['peak_MB'],'seconds',report['seconds'],flush=True)
    assert digest(nsm)==sha
    saved=torch.load('weights/adapt_vision.pt',weights_only=True)
    tail.load_state_dict(saved['block'])
    assert digest(tail)==saved['adapted']
    assert abs(evaluate()['mse']-best)<1e-7
    report['verified']=True; save()
    print("selected",report["selected"],flush=True)
if __name__=='__main__':main()
