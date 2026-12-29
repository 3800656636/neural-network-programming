# Functional program induction on held-out mappings. No trained proposer sees test program identities.
import numpy as np,csv,itertools,os,time
from pathlib import Path
S=[4101,4102,4103]
def dump(f,a):
 with open(f,'w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def execute(T,code,x):
 val=np.broadcast_to(x,(*code.shape[:-1],x.shape[-1]))
 for k in range(code.shape[-1]):val=T[code[...,k,None],val]
 return val
def numbers(c):
 return c.astype(int)@16**np.arange(3,-1,-1)
def codes(k):
 return ((np.asarray(k)[...,None]//16**np.arange(3,-1,-1))%16).astype('uint8')
def split_data():
 r=np.random.default_rng(54861)
 z=np.load('data/frozen_library.npz');full=z['simulator']
 order=r.permutation(65536);code=codes(order)
 result=execute(full,code,np.arange(96,dtype='uint8'))
 _,i=np.unique(result.view('V96').flatten(),return_index=True)
 i=r.permutation(i);code=code[i];result=result[i]
 n=len(i);test=512;val=512
 demo=r.random((n,96)).argsort(1).astype('uint8')
 np.savez_compressed('data/synthesis.npz',code=code,result=result,demo=demo,split=np.repeat([0,1,2],[n-val-test,val,test]))
 print(n,len(np.unique(numbers(code))))
def case(size=8):
 d=np.load('data/synthesis.npz')
 z=d['split']==2;gt=d['result'][z]
 x=d['demo'][z,:size];y=np.take_along_axis(gt,x,1)
 return x,y,gt,d['code'][z]
def boot(v,seed=46375):
 r=np.random.default_rng(seed);v=np.asarray(v,dtype='float64').ravel()
 return np.quantile(v[r.integers(len(v),size=(2000,len(v)))].mean(1),[.025,.975])
def report(T,x,y,gt,truth,pred,seed,method,dest='F3',extra=0):
 # [tasks,proposals,4], fixed demos. Each proposal is scored by learned executor then chosen using only demo terminations.
 n=len(x);v=execute(T,pred,x[:,None]);hit=(v==y[:,None]).sum(2)
 idx=hit.argmax(1);task=np.arange(n)
 solution=pred[task,idx];score=hit[task,idx]
 best=execute(T,solution,np.arange(96,dtype='uint8'))
 success=(best==gt).all(1)
 trainok=score==x.shape[1]
 first=execute(T,pred[:,0],np.arange(96,dtype='uint8'))
 firstok=(first==gt).all(1)
 OOD=((best==gt).sum(1)-score)/(96-x.shape[1])
 exact=(solution==truth).all(1)
 unique=1+(np.diff(np.sort(numbers(pred),axis=1),axis=1)!=0).sum(1)
 calls=np.where(trainok,idx+1,pred.shape[1])
 lo,hi=boot(success)
 r=dict(seed=seed,mode=method,budget=pred.shape[1],cases=n,demos=x.shape[1],extra=extra,top=firstok.mean(),found=trainok.mean(),full=success.mean(),lower=lo,upper=hi,hold=OOD.mean(),sameCode=exact.mean(),meanCalls=calls.mean(),unique=unique.mean())
 np.savez_compressed(f'raw/{dest}_{method}_{seed}.npz',pred=pred,idx=idx,success=success,trainok=trainok,held=OOD,exact=exact,firstok=firstok)
 print(seed,method,'first,train,all,held',np.round([r[k]for k in ['top','found','full','hold']],4),flush=True)
 return r
def evolve(T,x,y,r,prefix=None,rounds=4,stride=16):
 n=len(x)
 pool=r.integers(16,size=(n,stride,4),dtype='uint8') if prefix is None else prefix[:,:stride]
 assert pool.shape==(n,stride,4)
 j=np.arange(n)[:,None]
 for _ in range(1,rounds):
  fit=(execute(T,pool,x[:,None])==y[:,None]).sum(2)
  elite=np.argsort(-(fit+r.random(fit.shape)*.01),1)[:,:4]
  parents=pool[j,elite[j,r.integers(4,size=(n,stride))]]
  a=parents.copy()
  take=r.random(size=(n,stride,1))<.25
  a=np.where(take&(r.random(a.shape)<.50),parents[:,::-1],a)
  pos=r.integers(4,size=(n,stride,1))
  np.put_along_axis(a,pos,(np.take_along_axis(a,pos,axis=2)+r.integers(1,16,size=pos.shape))%16,2)
  if prefix is not None:a[:,-4:]=prefix[:,stride*_:stride*_+4]
  pool=np.concatenate([pool,a],1)
 return pool
def ambiguity():
 x,y,gt,truth=case();n=len(x)
 cat=np.load('data/frozen_library.npz');T=cat['machines'][0]
 code=codes(np.arange(65536));F=execute(T,code,np.arange(96))
 _,u=np.unique(F.view('V96').flatten(),return_index=True)
 z=F[u];sol=[];data=[];amb=[];extraout=[]
 for k in range(n):
  valid=np.arange(len(u));t=x[k];b=y[k]
  for j in range(len(t)):
   valid=valid[z[valid,t[j]]==b[j]]
   if j in [0,1,3,7]:amb.append(dict(task=k,shots=j+1,compatible=len(valid)))
  sol.append(code[u[valid[0]]])
  # Extra environment query at an input whose predictions disagree the most. Ground truth is revealed only there.
  nexts=[]
  for j in range(8):
   if len(valid)==1:break
   predictions=z[valid]
   counts=np.bincount((predictions+np.arange(96)*96).ravel(),minlength=96**2).reshape(96,96)
   ask=np.argmin((counts**2).sum(1))
   valid=valid[z[valid,ask]==gt[k,ask]]
   nexts.append(int(ask))
  extraout.append(dict(task=k,additional=len(nexts),left=len(valid),solved=bool((z[valid[0]]==gt[k]).all()),queries=' '.join(map(str,nexts))))
 dump('summary/F3_ambiguity.csv',amb);dump('summary/F3_query.csv',extraout)
 rt=report(T,x,y,gt,truth,np.array(sol)[:,None],4101,'exhaust')
 rt.update(budget=65536,meanCalls=np.mean(numbers(np.array(sol)))+1,unique=65536,top='')
 print('extra',np.mean([v['additional']for v in extraout]),np.mean([v['solved']for v in extraout]))
 return rt
def run():
 split_data()
 x,y,gt,truth=case();n=len(x);cat=np.load('data/frozen_library.npz');rows=[]
 for j,s in enumerate(S):
  r=np.random.default_rng(3800+s);T=cat['machines'][j]
  for name,q in [('enum64',np.broadcast_to(codes(np.arange(64)),(n,64,4))),('random',r.integers(16,size=(n,64,4),dtype='uint8')),('evolution',evolve(T,x,y,r))]:
   rows.append(report(T,x,y,gt,truth,q,s,name))
 rows.append(ambiguity())
 dump('summary/F3_basic.csv',rows)
if __name__=='__main__':run()
