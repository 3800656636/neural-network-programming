from bparts import *
from relate import agg
from scipy.stats import spearmanr
def group(x,cent):
 return closest(x.flatten(0,-2),cent).reshape(x.shape[:-1])
def table(a,b,k):
 return torch.bincount((a.reshape(-1)*k+b.reshape(-1)),minlength=k*k).reshape(k,k).double()
def norm(x):return x/x.sum(1,keepdim=True).clamp_min(1)
@torch.inference_mode()
def graph(net,C,s,split,N=2048):
 K=len(C)
 st,q,x,c=stimulus(s,split,N)
 y,p,h=net(x,c,trace=True);t=group(p,C)
 present=F.one_hot(t,K).flatten(1,2).any(1).double()
 co=present.T@present/N;prob=co.diagonal()
 mi=co*0
 for i in range(2):
  for j in range(2):
   a=present if i else 1-present;b=present if j else 1-present
   z=a.T@b/N
   mi+=z*((z+1e-10)/((a.mean(0)[:,None]*b.mean(0)[None,:])+1e-10)).log()
 links=dict(distance=-torch.cdist(C,C).double(),cosine=(F.normalize(C)@F.normalize(C).T).double(),
  cooccurrence=co,mi=mi,sequence=norm(table(t[:,:-1],t[:,1:],K)),
  incoming=prob[None,:].expand(K,K),outgoing=prob[:,None].expand(K,K))
 A=torch.zeros(K,K,dtype=torch.double)
 D=A.clone();T=A.clone();P=A.clone();E=A.clone();U=A.clone()
 indexes=torch.arange(4)
 for tick in range(2):
  for j in range(4):
   # True inhibition. Reuse the matching pre-write state, so this update changes nothing at that one site.
   old=h[:,tick-1] if tick else net.slot+net.low(x)
   def patch(i,v):
    if i!=tick:return v
    vv=v.clone();vv[:,j]=old[:,j]
    return vv
   _,after,_=net(x,c,trace=True,patch=patch)
   origin=t[:,tick,j];a=t[:,tick+1];b=group(after[:,tick+1],C)
   changed=a!=b
   for scope in [False,True]:
    sel=(indexes!=j)if scope else(indexes==j)
    row=origin[:,None].expand_as(a[:,sel]);ia=a[:,sel];ib=b[:,sel]
    oa=table(row,ia,K);ob=table(row,ib,K)
    moved=table(row[ia!=ib],ib[ia!=ib],K)
    if scope:U+=moved;D+=oa;P+=ob
    else:T+=moved;A+=oa;E+=ob
 output={}
 for key,total,altered,moved in [('site',A,E,T),('others',D,P,U)]:
  den=total.sum(1,keepdim=True)
  output[key]=(moved/den.clamp_min(1),(altered-total)/den.clamp_min(1),den.flatten())
 return links,output
def correlation(x,y):
 if x.std()<1.e-10 or y.std()<1.e-10:return 0.,0.
 return np.corrcoef(x,y)[0,1],spearmanr(x,y).statistic
def run():
 rows=[]
 for s in S:
  for name in arch:
   net=getnet(name,s)
   X=p_set(net,s,1,2048);C=km(X,32,s+4711)
   # Static graph and first intervention replicate. Fit effects on disjoint replica. Predict effects in a third sample.
   links,a=graph(net,C,s,11);_,fit=graph(net,C,s,12);_,test=graph(net,C,s,13)
   data=dict(centers=C,**links)
   for scope in a:
    for split,g in zip(('discover','fit','test'),(a,fit,test)):
     for k,v in zip(('new','signed','count'),g[scope]):data[scope+'_'+split+'_'+k]=v
    keep=(~np.eye(len(C),dtype=bool)) & (a[scope][2].numpy()[:,None]>=16)
    for kind,i in [('new',0),('signed',1)]:
     x={k:v.numpy()[keep]for k,v in links.items()}
     x['intervention']=a[scope][i].numpy()[keep]
     yy=fit[scope][i].numpy()[keep];y=test[scope][i].numpy()[keep]
     modes={k:[k] for k in x}
     modes.update(static=list(x)[:-1],all=list(x),intercept=[])
     for mode,keys in modes.items():
      design=np.stack([np.ones_like(yy)]+[x[k]for k in keys],1)
      w=np.linalg.lstsq(design,yy,rcond=1e-8)[0];v=design@w
      u=x.get(mode,v)
      pear,rho=correlation(u,y);pq,rq=correlation(v,y)
      den=np.mean((y-yy.mean())**2)
      r2=1-np.mean((v-y)**2)/max(1e-13,den)
      rows.append(dict(net=name,seed=s,scope=scope,effect=kind,mode=mode,n=int(keep.sum()),nvalid=int(keep.any(1).sum()),switch=float(test[scope][0].sum(1)@test[scope][2]/test[scope][2].sum()),rawCorr=pear,rawRho=rho,fitCorr=pq,fitRho=rq,R2=r2,mae=np.mean(abs(v-y))))
   atomicnp(f'raw/graph_{name}_{s}.npz',**data)
   print(name,s,'edges',int(keep.sum()),'effect',float(a['site'][0].sum(1).mean()),float(a['others'][0].sum(1).mean()),flush=True)
 dump('summary/B4_seed.csv',rows)
 dump('summary/B4.csv',agg(rows,['net','scope','effect','mode'],list(rows[0])[5:]))
if __name__=='__main__':run()

