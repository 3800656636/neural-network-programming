"""Causal functional scan on held-out windows with no simulator truth input."""
from tree import *
@torch.inference_mode()
def scan():
 torch.manual_seed(721);m=frozen();D=gettree(m)
 X,A,index=make(['combo'],range(50))
 with np.load(root/'combo.npz') as f:
  assert np.array_equal(f['index'],index[:,1:])
  leaf=f['leaf']
 # Six positions per episode using sampling strata; no access to task annotations.
 rng=np.random.default_rng(334)
 ix=np.array([rng.choice(chunk)for i in range(50)for chunk in np.array_split(np.flatnonzero(index[:,1]==i),6)])
 x=X[ix];a=A[ix];L=leaf[ix]
 del X,A
 normal=[]
 for u,v in zip(x.split(16),a.split(16)):
  p,h,*_=m(u[:,:3],v)
  normal.append(p[:,-1])
 base=torch.cat(normal)
 base_err=(base-x[:,3]).square().mean((1,2))
 Y=torch.as_tensor(L,device='cuda',dtype=torch.long)
 cols=counts(L)
 i,j=np.nonzero(cols)
 # Each shift is a one-to-one map on 144 sites, identical across inference rounds.
 # Controls preserve exact counts and across-round spatial recurrence of each cut.
 shifts=torch.randint(1,144,(len(ix),1,1),device='cuda')
 sites=(torch.arange(144,device='cuda').reshape(1,1,-1)+shifts)%144
 mapid=torch.as_tensor(np.concatenate([np.arange(k)for k in K]),device='cuda')
 div=torch.as_tensor(np.concatenate([np.full(k,K[-1]//k)for k in K]),device='cuda')
 cuts=torch.zeros((len(ix),len(paths()),3),device='cuda')
 z=torch.tensor(np.stack([i,j],1),device='cuda')
 import time
 t=time.time()
 print('active pairs',len(i),flush=True)
 for t0,pair in enumerate(z.split(32)):
  b,k=pair.T
  hit=Y[b]//div[k,None,None]==mapid[k,None,None]
  ctrl=hit.gather(2,sites[b].expand(-1,5,-1))
  mask=torch.cat((hit,ctrl))
  both=b.repeat(2)
  pred=m(x[both,:3],a[both],lambda r,h:h.masked_fill(mask[:,r,:,None],0.))[0][:,-1]
  e=(pred-x[both,3]).square().mean((1,2))-base_err[both]
  cuts[b,k,:2]=e.reshape(2,-1).T
  cuts[b,k,2]=(base[b]-pred[:len(b)]).square().mean((1,2))
  if t0%300==0:print(t0*32,round(time.time()-t,1),flush=True)
 assert digest(m)==D['sha']
 np.savez_compressed(root/'cuts.npz',index=index[ix,1:],ix=ix,counts=cols,base=base_err.cpu().numpy(),cuts=cuts.cpu().numpy(),paths=paths())
 print('completed',len(ix),len(i),time.time()-t,flush=True)
if __name__=='__main__':scan()
