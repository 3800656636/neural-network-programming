"""Identify motor families from unlabeled, shuffled action-conditioned NSM responses."""
from base import *
from track import getep,changes,Rot
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from extract import view
from collections import Counter
def adjusted_rand_score(a,b):
 m=np.zeros((3,3),int);np.add.at(m,(a,b),1)
 comb=lambda x:(x*(x-1)/2).sum()
 p,q=comb(m.sum(0)),comb(m.sum(1));e=p*q/comb(m.sum())
 return (comb(m)-e)/(.5*(p+q)-e)
def best(X,k):
 return min([kmeans2(X,k,iter=50,minit='++',seed=300+s) for s in range(16)],key=lambda r:np.sum((X-r[0][r[1]])**2))
def sil(x,y):
 d=cdist(x,x);u=np.unique(y);v=[]
 for i in range(len(x)):
  a=d[i,y==y[i]].sum()/max(1,int((y==y[i]).sum()-1))
  b=min(d[i,y==k].mean()for k in u if k!=y[i])
  v.append((b-a)/max(a,b,1e-9))
 return float(np.mean(v))
def signature(h,ids):
 # Temporal pooling per anonymous rollout, never combine two skills in one window.
 ans=[]
 for i in np.unique(ids):
  y=h[ids==i];ans.append(np.concatenate([q.mean(0) for q in np.array_split(y,4)]))
 return np.array(ans)
def event(H):
 b,e=max(changes(H),key=lambda z:z[1]-z[0])
 q=min(e-1,b+7);a=H[q:e]
 r=Rot.from_rotvec(H[[q,e-1],3:6])
 phi=float((r[1]*r[0].inv()).magnitude())
 disp=float(np.linalg.norm(a[-1,:2]-a[0,:2]))
 lift=float(a[:,2].max()-a[0,2])
 return b,e,q,[phi,disp,lift]
# Eight nodes, four temporal landmarks plus closure, rotation, transfer and elevation.
# Priors are qualitative actuator semantics, not learned object names.
def graph(y):
 I=np.eye(8)
 for k in range(3):I[k,k+1]=1
 I[2,4]=1;I[2,5:]=y;I[4,5:]=y
 I[5:,3]=y;I[5:,5:]=np.outer(y,y)
 return I
LEX={'原地旋转':[1,0,0],'近移放':[0,.5,1],'远移放':[0,1,1],'提起放回':[0,0,1],'贴面拖动':[0,1,0],'旋转举起':[1,0,1],'夹紧停止':[0,0,0]}
@torch.inference_mode()
def compute():
 torch.manual_seed(79);m=getnet('tri')
 tasks=('cup','pan','stove')
 XX=[];truth=[];sigs=[];durations=[];paths=[];clips=[]
 local=[];proj=torch.randn(256,16,device="cuda")/16
 for split,ids in [('fit',range(40)),('dev',range(40,45)),('test',range(45,50))]:
  x,a,I=make(tasks,ids);res=[];records=[]
  for z,b in zip(x.split(18),a.split(18)):
   f=view(m,z[:,:3],b);res.append(f['resp'].flatten(1).cpu().numpy())
   # Within-family refinement by time-local V changes as the hand approaches and carries.
   zz=b.clone();zz[:,-1]=0
   neutral=m(z[:,:3],zz)[1].mean(1)@proj
   records.append(neutral.cpu().numpy())
  ix=I[:,0]*50+I[:,1];sig=signature(np.concatenate(res),ix)
  V=np.concatenate(records)
  for i in np.unique(ix):
   v=V[ix==i];j=np.linalg.norm(v[1:]-v[:-1],axis=2).mean(1)
   # Native change in each quarter, retaining spatial addresses rather than pixels.
   local.append(np.stack([p.mean(0)-v[0] for p in np.array_split(v,4)][1:]).flatten())
  paths.extend([(tasks[i//50],int(i%50))for i in np.unique(ix)])
  sigs.append(sig);truth.extend((np.unique(ix)//50).tolist())
 fit=sigs[0];key=np.random.default_rng(153).permutation(len(fit))
 u,s,v=np.linalg.svd(fit[key]-fit.mean(0),full_matrices=False)
 rank=int((np.cumsum(s**2)/np.sum(s**2)<.93).sum()+1)
 all_x=(np.concatenate(sigs)-fit.mean(0))@v[:rank].T;Z=all_x[key].astype('d')
 candidates=[best(Z,k)for k in [2,3,4,5,6]];scores=[sil(Z,b)for c,b in candidates]
 # The three-primitive vocabulary constrains the number for the actual compiler.
 c=candidates[0][0];macro=cdist(all_x,c).argmin(1)
 big=int(np.bincount(macro[:len(key)]).argmax())
 ii=key[macro[key]==big];F=np.stack(local).astype('d')
 mean=F[ii].mean(0);F-=mean
 C=F[ii]@F[ii].T;e,Q=np.linalg.eigh(C);rank2=max(2,int(np.sum(e>np.mean(e))))
 emb=F@F[ii].T@(Q[:,-rank2:]/np.sqrt(e[-rank2:].clip(1e-6)))
 cc,y=best(emb[ii],2)
 idx=np.where(macro==big,cdist(emb,cc).argmin(1),2)
 print("parent",np.bincount(macro[:120]),"child rank",rank2,sil(emb[ii],y),flush=True)
 ids=idx[:len(fit)]
 print('silhouette',scores,'rank',rank,'counts',np.bincount(ids),flush=True)
 H=[getep(*pair)[0]for pair in paths[:len(fit)]]
 y=np.array([event(a)[3]for a in H])
 med=np.stack([np.median(y[ids==k],0)for k in range(3)])
 nodes=np.stack([graph(v)for v in (med/med.max(0).clip(.001)).clip(0,1)])
 vocab=np.stack([graph(z)for z in LEX.values()]);cost=cdist(nodes.reshape(3,-1),vocab.reshape(len(LEX),-1))**2
 row,col=linear_sum_assignment(cost);words=[list(LEX)[i]for i in col]
 res=dict(sha=digest(m),rank=rank,unsupervised_sil=scores,calibrated_K=3,train_ids=ids.tolist(),order=paths[:120],attributes=med.tolist(),words=words,nodes=nodes.tolist(),cost=cost.tolist(),lexicon=LEX)
 save(M/'family.json',res)
 print(med,words,flush=True)
 # Post hoc audit only. No identity of a file ever enters the clustering or graph cost.
 truth=np.array(truth);audit={}
 for part,sl in [('train',slice(120)),('dev',slice(120,135)),('test',slice(135,None))]:
  cross=np.array([np.bincount(truth[sl][idx[sl]==i],minlength=3)for i in range(3)])
  print(part,cross.tolist(),flush=True);audit[part]=dict(counts=cross.tolist(),n=int(cross.sum()),ari=float(adjusted_rand_score(truth[sl],idx[sl])))
 save(R/'family.json',dict(names=tasks,roles=words,**audit))
if __name__=='__main__':compute()
