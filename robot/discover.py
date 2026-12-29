from train import *
K=48
def label(h,C):
 return (F.normalize(h.float(),dim=-1)@C.T).argmax(-1)
@torch.no_grad()
def run():
 torch.manual_seed(815)
 m=load();X,A,I=make()
 # Unlabeled spherical clustering. Fit centroids to a subsample, assign ALL native proposals.
 chunks=[]
 for x,a in zip(X.split(16),A.split(16)):
  v=m(x[:,:3],a)[1].flatten(0,2)
  chunks.append(v[torch.randperm(len(v),device=v.device)[:1024]])
 U=F.normalize(torch.cat(chunks),dim=-1)
 C=U[torch.randperm(len(U))[:K]]
 for _ in range(35):
  y=label(U,C);t=torch.zeros_like(C).index_add_(0,y,U)
  C=F.normalize(t,dim=-1)
 assert C.norm(dim=-1).min()>.9
 ids=[];slotmass=[]
 for x,a in zip(X.split(16),A.split(16)):
  p,v,g,s=m(x[:,:3],a)
  ids.append(label(v,C));slotmass.append(s.mean((0,1)))
 L=torch.cat(ids);n=L.numel()
 M=F.one_hot(L.flatten(1),K).sum(1).float().cpu().numpy()
 active=(M>0).astype(float);Fq=active.mean(0)
 joint=active.T@active/len(M)
 mi=np.zeros_like(joint)
 for P,Q in [(joint,np.outer(Fq,Fq)),(Fq[:,None]-joint,np.outer(Fq,1-Fq)),(Fq[None,:]-joint,np.outer(1-Fq,Fq)),(1-Fq[:,None]-Fq[None,:]+joint,np.outer(1-Fq,1-Fq))]:
  mi+=P*np.log(np.maximum(1e-12,P)/np.maximum(1e-12,Q))
 trans=(L[:,:-1]*K+L[:,1:]).flatten().bincount(minlength=K*K).view(K,K)
 print('assigned',n,'min cluster',M.sum(0).min(),flush=True)
 # Delete the naturally occurring members of a group on rounds 1-4.
 # Record the change of next-round proposals at unchanged original labels.
 idx=torch.randperm(len(X))[:96];flow=torch.zeros(K,K,device='cuda')
 support=torch.zeros_like(flow);impact=torch.zeros(K,device='cuda');nwin=torch.zeros_like(impact)
 for ii in idx.split(16):
  x=X[ii,:3];a=A[ii];l=L[ii];base,v,*_=m(x,a)
  for j in range(K):
   hit=l==j
   mask=hit[:,:4];target=l[:,1:][mask]
   # Later rounds include cumulative propagation of earlier erasures.
   # Use the pre-intervention proposal at each receiving round instead of its post-mask value.
   raw=[]
   def cut(k,h):
    raw.append(h)
    return h.masked_fill(hit[:,k,:,None],0.)if k<4 else h
   p=m(x,a,cut)[0]
   diff=(torch.stack(raw[1:],1)-v[:,1:]).square().mean(-1)
   flow[j].scatter_add_(0,target,diff[mask]);support[j].scatter_add_(0,target,torch.ones_like(diff[mask]))
   impact[j]+=(p[:,-1]-base[:,-1]).square().mean((1,2)).sum();nwin[j]+=mask.flatten(1).any(1).sum()
 out=dict(centers=C.cpu(),count=M.sum(0),relation=(C@C.T).cpu(),transition=trans.cpu(),mi=mi,intervention=(flow/support.clamp_min(1)).cpu(),support=support.cpu(),output_shift=(impact/nwin.clamp_min(1)).cpu(),windows=nwin.cpu(),slots=torch.stack(slotmass).mean(0).cpu(),sha=digest(m))
 np.savez('runs/graph.npz',**out)
 np.savez_compressed('runs/assignments.npz',group=L.byte().cpu().numpy(),index=I)
 print('active',int((M.sum(0)>0).sum()),'tested',int((nwin>0).sum()),'top shift',out['output_shift'].topk(5),'slot mass',out['slots'])
if __name__=='__main__':run()
