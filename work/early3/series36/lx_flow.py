from lx_native import *
from lx_graph import getidx
from scipy.special import softmax
from torch import nn
def flow(w,c):
 torch.manual_seed(26512)
 n,r,d=c.shape
 X=torch.cat([w.repeat_interleave(r,0)*10,torch.eye(r,device='cuda').repeat(n,1)*3],1)
 y=c.reshape(-1,d);mu=y.mean(0);sd=(y-mu).square().mean().sqrt()
 target=(y-mu)/sd
 net=nn.Sequential(nn.Linear(121+X.shape[-1],256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,120)).cuda()
 op=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
 for j in range(1350):
  a=torch.randn(192,d,device='cuda');t=torch.rand(192,1,device='cuda')
  ix=torch.randint(len(X),(192,),device='cuda')
  loss=(net(torch.cat([a.lerp(target[ix],t),t,X[ix]],1))-(target[ix]-a)).square().mean()
  op.zero_grad(set_to_none=True);loss.backward();op.step()
 with torch.no_grad():
  x=torch.randn(len(X)*32,d,device='cuda')
  for j in range(32):x+=net(torch.cat([x,x.new_full((len(x),1),j/32),X.repeat(32,1)],1))/32
  return (x.view(32,len(X),120).mean(0)*sd+mu).view(n,r,120)
@torch.inference_mode()
def evaluate(net,made,idx,s):
 neutral=T(np.load(o/f'intervention{s}.npz')['neutral'])
 total=torch.zeros(idx.size,6,device='cuda',dtype=torch.float64)
 for k in range(512,640,8):
  f=parts(k);z,a,(base,v)=getrows(net,f,s)
  target=T(f['y'][s,:,:16].reshape(-1,1536))
  ids=getidx(s,k);active=np.zeros((128,int(idx.max()+2 if idx.max()>=ids.max() else ids.max()+2)),bool)
  active[np.arange(128)[:,None],ids.reshape(128,-1)]=True
  ii,jj=np.where(active[:,idx.flatten()])
  index=L(ids)
  for b in range(0,len(ii),128):
   i=L(ii[b:b+128]);j=L(jj[b:b+128]);sel=index[i]==L(idx.flatten())[j,None,None]
   def err(x):return (x-target[i]).square().mean(1)
   vals=[torch.ones_like(i),err(base[i])]
   for vec in [None,made.flatten(0,1)[j],made.roll(1,0).flatten(0,1)[j]]:
    calls=[]
    def hk(m,ins,outp):
     t=len(calls);calls.append(t)
     return torch.where(sel[:,t,:,None],neutral[t] if vec is None else vec[:,None],outp)
    handle=net.make.register_forward_hook(hk)
    try:y=net(z[i],a[i],1)[:,0]
    finally:handle.remove()
    vals.append(err(y))
   vals.append(sel.sum((1,2)))
   total.index_add_(0,j,torch.stack(vals,1).double())
 return ar(total).reshape(*idx.shape,6)
def main():
 net=load()[-1];orig=digest(net)
 for s in [0,1]:
  f=np.load(o/f'graph{s}.npz');q=f['q'];idx=np.argsort(-q,axis=1)[:,:4]
  c=T(f['centers']);made=flow(T(f['word']),c[L(idx)])
  count=int((assign(made.flatten(0,1),c)==L(idx.flatten())).sum())
  print('flow',s,count,flush=True)
  total=evaluate(net,made,idx,s)
  n,base,off,after,wrong,nsite=total.transpose(2,0,1)
  rel=-(after-base)/(np.abs(off-base).sum(1,keepdims=True)/n.sum(1,keepdims=True).clip(1)*n.clip(1)).clip(1e-8)
  bump=np.clip(rel,-1,1)*n/(n+16)
  boost=np.zeros_like(q);np.put_along_axis(boost,idx,bump,axis=1)
  dest=softmax(np.log(q.clip(1e-15))+boost,axis=1)
  post=q
  for j in range(24):
   post=.5*(post+dest)
   if abs(post-dest).max()<1e-7:break
  print('feedback',s,j,'n',n.sum(),'better vs off/wrong',int((after<off).sum()),int((after<wrong).sum()),flush=True)
  np.savez(o/f'bridge{s}.npz',anchors=idx,post=post,delta=boost,flow=ar(made),cost=total,accuracy=count)
 assert orig==digest(net)
if __name__=='__main__':main()
