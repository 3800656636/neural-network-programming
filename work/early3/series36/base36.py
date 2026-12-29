from pathlib import Path
import sys, os, math,time, json, csv, io, hashlib, itertools, gc
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
dev='cuda'
def G(s):return torch.Generator(device=dev).manual_seed(int(s))
def cpu(v): return v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
def to(x,dtype=None):return torch.as_tensor(x,dtype=dtype,device=dev)
def npar(m):return sum(p.numel() for p in m.parameters())
def jdump(f,ob):
 path=Path(f);path.parent.mkdir(exist_ok=True,parents=True)
 path.write_text(json.dumps(ob,indent=1,ensure_ascii=False,allow_nan=False,default=lambda x:x.item()),encoding='utf-8')
def dump(f,rows):
 rows=list(rows);assert len(rows)
 path=Path(f);path.parent.mkdir(exist_ok=True,parents=True)
 with open(path,'w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def read(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
def loadpt(f):return torch.load(f,weights_only=True,map_location=dev)
def atomicnp(f,**data):
 path=Path(f); tmp=path.with_suffix('.tmp.npz')
 np.savez_compressed(tmp,**{k:cpu(v)for k,v in data.items()});os.replace(tmp,path)
def gpuinfo():
 return {'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),'available':torch.cuda.mem_get_info()[0]//1048576}
def digest(m):
 hh=hashlib.sha256()
 for x in m.state_dict().values():hh.update(cpu(x).tobytes())
 return hh.hexdigest()
def graphlearn(net,lossfun,numsteps,bs,n,seed,lr=.002,wd=.001,cb=None,checkpoints=(),schedule=True,clip=1.,captured=True,params=None):
 # Four warm-up updates on real batches. CUDA graph capture itself does not execute the update.
 assert numsteps>5
 optpar=list(params) if params is not None else [p for p in net.parameters() if p.requires_grad]
 learning=torch.tensor(lr,device=dev,dtype=torch.float32)
 opt=torch.optim.AdamW(optpar,lr=learning,weight_decay=wd,betas=(.9,.985),capturable=True,fused=True)
 order=torch.randint(n,(numsteps,bs),generator=G(seed),device=dev)
 ix=order[0].clone()
 def step():
  opt.zero_grad(set_to_none=True)
  loss=lossfun(ix)
  loss.backward()
  if clip:torch.nn.utils.clip_grad_norm_(optpar,clip,foreach=True)
  opt.step()
  return loss
 scale=np.linspace(0,1,numsteps)
 warm=min(60,int(.08*numsteps))
 rates=lr*(.08+.92*.5*(1+np.cos(np.pi*np.clip((scale-.10)/.90,0,1)))) if schedule else np.full(numsteps,lr)
 if warm>0 and schedule:rates[:warm]*=np.linspace(.15,1,warm)
 rates=to(rates,torch.float32)
 torch.cuda.synchronize()
 stream=torch.cuda.Stream()
 stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for j in range(4):
   learning.copy_(rates[j]);ix.copy_(order[j]);last=step()
 del last
 torch.cuda.current_stream().wait_stream(stream)
 if captured:
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):last=step()
 from pace import Pacer
 pacer=Pacer()
 for j in range(4,numsteps):
  learning.copy_(rates[j]);ix.copy_(order[j])
  if captured:graph.replay()
  else:last=step()
  pacer.tick(j+1)
  if cb and j+1 in checkpoints:cb(j+1,last.detach())
 torch.cuda.synchronize()
 countstep=int(opt.state[optpar[0]]['step'])
 assert countstep==numsteps,(countstep,numsteps)
 return float(last.detach())
def ci_group(x):
 v=np.asarray(x).reshape(-1)
 m=v.mean();se=1.96*v.std(ddof=1)/np.sqrt(len(v))
 return [float(t)for t in (m,m-se,m+se)]



