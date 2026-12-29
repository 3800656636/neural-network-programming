# Active identification in a finite hypothesis class, with misspecified and noisy blind challenges.
from synth import *
def run():
 cat=np.load('data/frozen_library.npz')
 T=cat['machines'][0];Z=cat['simulator']
 c=codes(np.arange(65536));allin=np.arange(96,dtype='uint8')
 f=execute(T,c,allin);_,a=np.unique(f.view('V96').flatten(),return_index=True)
 reps=f[a];c=c[a];K=len(reps)
 rr=np.random.default_rng(809922)
 x,y,u,truth=case();n=len(u)
 conf={q.tobytes()for q in reps}
 ood=[]
 for v in execute(Z,rr.integers(16,size=(4096,5),dtype='uint8'),allin):
  if v.tobytes() not in conf:ood.append(v);conf.add(v.tobytes())
  if len(ood)==n:break
 assert len(ood)==n
 commands={};summary=[]
 for split,expect in [('clean',u),('five',np.array(ood)),('noisy',u)]:
  demos=np.take_along_axis(expect,x,axis=1)
  if split=='noisy':demos[:,0]=(demos[:,0]+1)%96
  for policy in ['active','random']:
   rec=np.zeros((n,9,6),float);queries=np.full((n,8),-1,int);results=np.full((n,9,4),255,dtype='uint8')
   for i in range(n):
    valid=np.arange(K)
    for a0,b0 in zip(x[i],demos[i]):valid=valid[reps[valid,a0]==b0]
    remain=np.setdiff1d(allin,x[i]);rr.shuffle(remain)
    for j in range(9):
     if len(valid):
      key=valid[0];results[i,j]=c[key]
      rec[i,j]=[len(valid),len(valid)==1,0,np.all(reps[key]==expect[i]),np.mean(reps[key]==expect[i]),np.sum(queries[i]>=0)]
     else:rec[i,j]=[0,0,1,0,0,np.sum(queries[i]>=0)]
     if j==8 or not len(valid):continue
     if policy=='active' and len(valid)>1:
      counts=np.bincount((reps[valid]+np.arange(96)*96).ravel(),minlength=96**2).reshape(96,96)
      q=np.argmin((counts**2).sum(1))
     elif policy=='active' and split=='clean':continue
     else:q=next(k for k in remain if k not in queries[i])
     queries[i,j]=q
     valid=valid[reps[valid,q]==expect[i,q]]
   for j in range(9):
    k,unique,empty,solved,at,used=rec[:,j].T
    summary.append(dict(split=split,policy=policy,budget=j,n=n,meanQueries=used.mean(),remaining=k.mean(),unique=unique.mean(),abstain=empty.mean(),all=solved.mean(),meanMatch=at.mean(),falseUnique=((unique==1)&(solved==0)).mean()))
   commands[split+'_'+policy+'_c']=results;commands[split+'_'+policy+'_q']=queries;commands[split+'_'+policy+'_stats']=rec
   print(split,policy,np.round(np.mean(rec[:,[0,1,2,4,8],3],0),3))
 np.savez_compressed('raw/F3_active.npz',**commands)
 dump('summary/F3_active.csv',summary)
if __name__=='__main__':run()
