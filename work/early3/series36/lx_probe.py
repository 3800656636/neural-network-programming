from lx_native import *
from lx_tree import index,parent
def indexes(s,k):
 f=o/'anonym'/f'i{s}_{k}.npy'
 return np.load(f).astype('i')
@torch.inference_mode()
def main():
 net=load()[-1];rng=np.random.default_rng(85201)
 for s in [0,1]:
  tree=dict(np.load(o/f'tree{s}.npz'));n=len(tree['root'])
  dev=range(s*256,(s+1)*256,8)
  for k in range(512,896,8):
   d=parts(k);p=o/'anonym'/f'i{s}_{k}.npy'
   if not p.exists():np.save(p,index(d['v'][s],parent(d,s),tree).astype('int16'))
  # Same-position, same-round neutral point, learned separately in each table.
  neutral=T(np.mean([parts(k)['v'][s].mean(0,dtype='f')for k in dev],axis=0))
  trans=np.zeros((n,n));cnt=np.zeros(n);energy=np.zeros(n);effect=np.zeros(n)
  for k in dev:
   f=parts(k);z,a,(pred,v)=getrows(net,f,s)
   idx=indexes(s,k);target=T(f['y'][s,:,:16].reshape(-1,1536))
   h=idx.reshape(128,-1);ids=L(idx)
   # Sample 6 unique active clusters, favouring sites with low activation counts.
   masks=np.zeros((128,n+1),bool);masks[np.arange(128)[:,None],h]=True
   masks=masks[:,:n]
   choice=(rng.random(masks.shape)*masks).argsort(1)[:,-6:]
   for j in range(6):
    select=choice[:,j];mask=(ids==L(select)[:,None,None])
    def no(m,inp,q):
     tick=len(trace);patch=torch.where(mask[:,tick,:,None],neutral[tick],q);trace.append(patch)
     return patch
    trace=[];hnd=net.make.register_forward_hook(no)
    try:y=net(z,a,1)[:,0]
    finally:hnd.remove()
    # Directed edge i -> j measures alteration of downstream proposals j following inhibition of i.
    diff=(torch.stack(trace,1)-v).square().mean(-1).sqrt().masked_fill(mask,0.)
    valid=ar(mask.any((1,2)));cnt+=np.bincount(select,weights=valid,minlength=n)
    energy+=np.bincount(select,weights=ar((y-pred).square().mean(1)),minlength=n)
    effect+=np.bincount(select,weights=ar(((y-target).square()-(pred-target).square()).mean(1)),minlength=n)
    ix=select[:,None,None]*n+idx;keep=idx>=0
    trans+=np.bincount(ix[keep],weights=ar(diff)[keep],minlength=n*n).reshape(n,n)
   if k%64==0:print(s,k,int(cnt.sum()),flush=True)
  np.savez(o/f'intervention{s}.npz',neutral=ar(neutral),cnt=cnt,energy=energy/np.maximum(cnt,1),effect=effect/np.maximum(cnt,1),links=trans/np.maximum(cnt[:,None],1))
  print('covered',s,(cnt>0).sum(),n,flush=True)
if __name__=='__main__':main()

