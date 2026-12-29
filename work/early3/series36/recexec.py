# Entrypoint for an isolated interpreter. Only torch, NumPy, compiled weights, the observation file and programs are required.
import numpy as np, torch,sys,time
from pathlib import Path
torch.set_num_threads(1)
def encode(ids,prev,now):
 return torch.cat([torch.eye(4)[ids],torch.eye(8)[prev],torch.eye(8)[now]],-1)
@torch.inference_mode()
def run():
 m=torch.jit.load('model.pt',map_location='cpu').eval()
 d=np.load('test.npz')
 state=[torch.from_numpy(d[k]).long()for k in ['identity','prior','current']]
 hist={};n=len(state[0]);bs=128 if m.key.size(0)>256 else 512
 for policy in d['order']:
  ids,prev,now=state
  events=d[policy].tolist()
  if m.key.size(0)in [32,256] and policy not in ['primary','off']:continue
  seq=[];seen=[]
  for j,event in enumerate(events):
   x=encode(ids,prev,now)
   rel={'wrongLink':1,'self':0}.get(policy,-1)
   link=torch.arange(4).roll(rel)[None,:].expand(n,-1)
   op=torch.full((n,),event,dtype=torch.long)
   out=[]
   for i in range(0,n,bs):
    sl=slice(i,i+bs)
    y,b,idx,addr=m(x[sl],op[sl],link[sl])
    out.append(torch.stack([y.argmax(2),b.argmax(2),idx,addr,m.cid[idx]],-1))
   v=torch.cat(out)
   z=v[:,:,0]
   if event==8:assert torch.equal(z,v[:,:,1]) and (v[:,:,3]==-1).all()
   prev,now=now,z
   seq.append(z.byte());seen.append(v[:,:,4].bool())
   if not j:hist[str(policy)+'_first']=v.numpy().astype(np.int16)
  hist[str(policy)+'_seq']=torch.stack(seq).numpy()
  hist[str(policy)+'_read']=torch.stack(seen).numpy()
 np.savez_compressed('output.npz',**hist)
if __name__=='__main__':run()

