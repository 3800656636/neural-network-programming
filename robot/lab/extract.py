"""Anonymous native impulse view, factored skill discovery data. No scalar robot observation, label, task or instruction enters the procedure."""
from models import *
D=L/'source/blind'
def seq(i,split='fit'):
 return np.load(D/f'{split}{i}.npz')
def collect(split='fit'):
 tx=[];ta=[];ti=[]
 for i in range(80 if split=='fit'else 10):
  with seq(i,split)as f:
   a=f['a'];z=f['x']
   j=np.arange(len(a)-2)
   tx.append(z[j[:,None]+np.arange(4)])
   ta.append(a[j[:,None]+np.arange(3)])
   ti.extend((i,k)for k in j)
 return tensors(np.concatenate(tx)),tensors(np.concatenate(ta)),np.asarray(ti)
def view(m,x,a,d=None):
 # Emit latent response to a candidate chunk, conditioned on identical history.
 z=a.clone();z[:,-1]=0
 p,v,g,_=m(x,z);q,w,*_=m(x,a)
 h=(w-v).float()
 # Pool native responses, never the pixels, and keep all five computational rounds.
 result=dict(base=v.mean(2),resp=h.mean(2),magnitude=h.square().mean((2,3)))
 if d is not None:
  idx=assign(v,d)
  by_id=torch.arange(180,device='cuda')
  by_id=(idx.flatten(1)[:,:,None]==by_id).float()
  result['count']=by_id.sum(1)
  result['energy']=(h.square().mean(-1).reshape(len(x),1,720)@by_id).squeeze(1)
 return result
@torch.inference_mode()
def run(key,split):
 m=model(key);d=centers(key,m)
 X,A,I=collect(split);buf=[]
 for x,a in zip(X.split(16),A.split(16)):buf.append(view(m,x[:,:3],a,d))
 raw={k:torch.cat([s[k]for s in buf]).cpu().numpy()for k in buf[0]}
 np.savez_compressed(M/f'view_{key}_{split}.npz',index=I,**raw)
 print('view',key,split,I.shape,digest(m),flush=True)
if __name__=='__main__':
 for key in 'AB':
  for split in ['fit','dev','audit']:run(key,split)

