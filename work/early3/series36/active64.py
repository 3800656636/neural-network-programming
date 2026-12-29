# Finite hypothesis and learned proposal sets. Keep identical example budgets and return "no program" if no hypotheses survive.
from synth import *
from relate import agg
def main():
 cat=np.load('data/frozen_library.npz')
 x,y,target,_=case()
 zz=np.arange(96)
 modes=['numeric_beam','qwen_beam','shuffled_beam','evolution','random']
 rows=[];audit={}
 for j,s in enumerate(S):
  T=cat['machines'][j]
  for mode in modes:
   Q=np.load(f'raw/F3_{mode}_{s}.npz')['pred']
   Z=execute(T,Q,zz)
   info=np.zeros((len(Q),6,6));queried=np.full((len(Q),5),-1);installed=np.full((len(Q),6,4),255,dtype=np.uint8)
   for i,z in enumerate(Z):
    # Remove functional aliases, preserve the proposer's order. The correct target is never used to choose a test input.
    _,p=np.unique(z,axis=0,return_index=True);p=np.sort(p)
    valid=p[np.all(z[p][:,x[i]]==y[i],axis=1)]
    for t in range(6):
     if len(valid)==0:continue
     guess=valid[0];f=z[guess]
     info[i,t]=[1,len(valid)==1,len(valid),np.all(f==target[i]),np.mean(f==target[i]),(z[valid]==target[i]).all(1).any()]
     installed[i,t]=Q[i,guess]
     if t==5 or len(valid)==1:continue
     counts=np.bincount((z[valid]+zz*96).ravel(),minlength=96**2).reshape(96,96)
     q=np.argmin((counts**2).sum(1))
     queried[i,t]=q;valid=valid[z[valid,q]==target[i,q]]
   for t in range(6):
    keep,unique,many,ok,a,upper=info[:,t].T
    rows.append(dict(seed=s,mode=mode,queries=t,n=len(Q),meanQueries=(queried[:,:t]>=0).sum(1).mean(),coverage=keep.mean(),unique=unique.mean(),falseUnique=(unique*(1-ok)).mean(),full=ok.mean(),holdAll=a.mean(),upper=upper.mean()))
   audit[f'{mode}_{s}_chosen']=installed;audit[f'{mode}_{s}_queries']=queried;audit[f'{mode}_{s}_stats']=info
 dump('summary/F3_active64_seed.csv',rows)
 dump('summary/F3_active64.csv',agg(rows,['mode','queries'],list(rows[0])[3:]))
 np.savez_compressed('raw/F3_active64.npz',**audit)
def guard():
 d=np.load('raw/F3_tolerant.npz')
 T=np.load('data/frozen_library.npz')['machines'][0]
 rows=[];audit={}
 for group in ('out','error','four','five'):
  z=group+'_tolerant5_';truth=d[group+'_answer'];n=len(truth)
  c=d[z+'codes'][:,8];cnt=d[z+'stat'][:,8,0]
  pred=np.tile(np.arange(96),(n,1))
  for i,u in enumerate(c):pred[i]=execute(T,u[u<16],np.arange(96))
  x=d['x'];queries=d[z+'ask']
  errors=pred!=truth
  # Exact probability that an untouched random audit of k distinct states misses every error, averaging over audit order analytically.
  detail=np.zeros((n,9))
  for i in range(n):
   if cnt[i]!=1:continue
   left=np.setdiff1d(np.arange(96),np.r_[x[i],queries[i]])
   # Exclude the eight possibly corrupt original demos. One could have been wrong only on such a state.
   e=errors[i,left].sum();N=len(left)
   for q,k in enumerate([0,1,2,4,8,16,32,64,96]):
    if k==96:detail[i,q]=not errors[i].any()
    elif e==0:detail[i,q]=1.
    else:detail[i,q]=np.prod(1.-e/(N-np.arange(k)))if N-e>=k else 0.
  for q,k in enumerate([0,1,2,4,8,16,32,64,96]):
   wrong=errors.any(1)
   rows.append(dict(group=group,validation=k,n=n,wrongAccepted=(detail[:,q]*wrong).mean(),okAccepted=(detail[:,q]*(~wrong)).mean(),abstain=1-detail[:,q].mean()))
  audit[group+'_wrong']=errors;audit[group+'_accept']=detail
 dump('summary/F3_check.csv',rows)
 np.savez_compressed('raw/F3_check.npz',**audit)
if __name__=='__main__':main();guard()

