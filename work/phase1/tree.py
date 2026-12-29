"""Nested spherical clustering of ALL native propositions. No names or simulator input."""
from extend_nsm import *
BRANCH=(5,4,3,3)
K=np.cumprod(BRANCH).tolist()
def paths():
 ps=[''];out=[]
 for b in BRANCH:
  ps=[p+'.'+str(i+1) if p else str(i+1)for p in ps for i in range(b)]
  out.extend(ps)
 return out
def norm(x):
 return F.normalize(x.float(),dim=-1)
def fit_node(u,ids,b,steps=21):
 # Warm start on a subset. Last iterations assign every item to its closest local center.
 assert len(ids)>=b*4
 sub=ids[torch.randperm(len(ids),device='cuda')[:min(len(ids),36000)]]
 c=norm(u[sub[:b]])
 tiles=[]
 for it in range(steps):
  total=torch.zeros_like(c);tiles=[]
  for batch in (sub if it<steps-4 else ids).split(65536):
   h=u[batch];q=(h@c.half().T).argmax(1)
   weights=(torch.arange(b,device='cuda')[:,None]==q).float()
   total.add_(weights@h.float());tiles.append(q)
  assert (total.norm(dim=1)>1.e-5).all()
  c=norm(total)
 return c
def fit(m):
 X,A,I=make()
 U=torch.empty((len(X),5,144,256),device='cuda',dtype=torch.float16)
 for t,(x,a)in enumerate(zip(X.split(16),A.split(16))):
  U[t*16:t*16+len(x)]=m(x[:,:3],a)[1].half()
 del X,A
 mean=U.mean((0,2),dtype=torch.float32)
 for tile in U.split(64):
  tile.copy_(norm(tile.float()-mean[None,:,None]))
 U=U.flatten(0,2)
 print('all native vectors',U.shape,'mem',torch.cuda.max_memory_allocated()/1e6,flush=True)
 centers=[];parent=torch.zeros(len(U),device='cuda',dtype=torch.long)
 for level,b in enumerate(BRANCH):
  cs=[];nextids=torch.empty_like(parent)
  for g in range(1 if level==0 else K[level-1]):
   ids=torch.where(parent==g)[0];c=fit_node(U,ids,b)
   for tile in ids.split(65536):
    nextids[tile]=g*b+(U[tile]@c.half().T).argmax(1)
   cs.append(c)
  parent=nextids;counts=parent.bincount(minlength=K[level])
  centers.append(torch.stack(cs))
  print('level',level+1,'groups',len(counts),'min max',int(counts.min()),int(counts.max()),flush=True)
 return dict(mean=mean,centers=centers,sha=digest(m),branch=BRANCH)
def assign(v,D):
 # Cluster ONLY raw NSM proposals, prior to gating. Remove per-round means.
 U=norm(v.half().float()-D['mean'][None,:,None]).flatten(0,2).half()
 parent=torch.zeros(len(U),device='cuda',dtype=torch.long)
 for b,c in zip(BRANCH,D['centers']):
  # GEMM one against all, then restrict candidates to children of the assigned parent.
  score=U@c.flatten(0,1).half().T
  cols=parent[:,None]*b+torch.arange(b,device='cuda')
  parent=b*parent+score.gather(1,cols).argmax(1)
 return parent.reshape(v.shape[:-1])
def gettree(m):
 D=torch.load(root/'centers.pt',map_location='cuda',weights_only=True)
 assert D['sha']==digest(m)
 return D
def export(m,D,task):
 X,A,I=make([task],range(50))
 slots=[];arrays=[];neutral=[];gs=[]
 for x,a in zip(X.split(16),A.split(16)):
  p,v,g,s=m(x[:,:3],a)
  arrays.append(assign(v,D).to(torch.uint8).cpu().numpy())
  gs.append(g[...,1].half().cpu().numpy())
  z=a.clone();z[:,-1]=0
  neutral.append(assign(m(x[:,:3],z)[1],D).to(torch.uint8).cpu().numpy())
 y=np.concatenate(arrays)
 np.savez_compressed(root/(task+'.npz'),leaf=y,index=I[:,1:],neutral=np.concatenate(neutral),gate=np.concatenate(gs))
 print('saved',task,len(I),'peak',torch.cuda.max_memory_allocated()/1e6,flush=True)
def counts(leaf):
 h=leaf.reshape(len(leaf),-1)
 y=np.zeros((len(h),K[-1]),dtype=np.int32)
 np.add.at(y,(np.arange(len(h))[:,None],h),1)
 return np.concatenate([y.reshape(len(h),k,-1).sum(-1)for k in K],axis=1)
def training():
 data=[]
 for task in ['bowl','close']:
  with np.load(root/(task+'.npz'))as f:
   mask=f['index'][:,0]<40;data.append([f[k][mask]for k in ('leaf','gate')])
 return [np.concatenate(x)for x in zip(*data)]
def stats():
 leaf,g=training();h=counts(leaf);corr=np.corrcoef(h.T)
 info=[]
 for k in K:
  a=(leaf//(K[-1]//k)).astype('int32');n=np.bincount(a.ravel(),minlength=k)
  rd=np.bincount((a*5+np.arange(5)[None,:,None]).ravel(),minlength=k*5).reshape(k,5)
  gate=np.bincount(a.ravel(),weights=g.ravel(),minlength=k)/n
  for i in range(k):
   idx=len(info)
   info.append(dict(path=paths()[idx],vectors=int(n[i]),windows=int((h[:,idx]>0).sum()),rounds=rd[i].tolist(),gate=round(float(gate[i]),4)))
 (root/'inventory.json').write_text(json.dumps(info,indent=1))
 np.savez_compressed(root/'coactivation.npz',corr=corr,paths=paths())
@torch.inference_mode()
def main():
 torch.manual_seed(355);m=frozen()
 if 'reuse'in sys.argv:D=gettree(m)
 else:
  D=fit(m);torch.save(D,root/'centers.pt')
 for task in ['bowl','close','combo']:export(m,D,task)
 stats()
if __name__=='__main__':main()
