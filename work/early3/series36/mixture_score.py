from mixture_build import *
def outcome():
 raw=[];book={}
 for s in range(6101,6109):
  meta=dense(f'data/soft_vault_{s}.npz');r=np.load(f'raw/mb_reply_{s}.npy',mmap_mode='r')
  ref=meta['vectors'][meta['answer']]
  assert np.max(np.linalg.norm(meta['vectors'][meta['keyB']]-np.load(f'raw/mb_safety_{s}.npy'),axis=1))<.1
  for i,res in enumerate(r):
   e=np.linalg.norm(res-ref,axis=1)[meta['restore']].reshape(256,64)
   v=[(e<=.1).all(1).mean(),(e<=.1).mean(),e.mean()]
   book[s,i]=v
   raw.append(dict(seed=s,bank=i,whole=v[0],item=v[1],error=v[2]))
 write('summary/mb_play.csv',raw)
 return {(v['conf'],int(v['active']),int(v['n']),int(v['seed']),int(v['panel'])):book[int(v['seed']),int(v['bank'])]for v in read('summary/mb_deploy.csv')}
def score():
 t,names=traces()
 obs=outcome()
 truth=[]
 cls=read('summary/C1_words.csv')
 for s in range(6101,6109):
  f={v['word']:int(v['motif'])for v in cls if int(v['seed'])==s}
  code=np.array([f[q]for q in sorted(f)])
  truth.append(np.flatnonzero((PT==code).all(1)).item())
  u=dense(f'data/mb_vault_{s}.npz')
  # Every new rule table must be distinct from all held-out program branches.
  v=dense(f'data/soft_vault_{s}.npz')
  assert not set(map(tuple,u['program'].reshape(-1,8)))&set(map(tuple,v['law'].reshape(-1,8)))
 truth=np.array(truth)[:,None,None]
 out=[];delta=[];extra=[];values={}
 for j,name in enumerate(names):
  real=j<3
  for k in (0,1):
   x=t[:,:,j,k];acc=accepted(x)
   assert ((np.diff(np.sort(x[...,0],axis=2),axis=2)>0)).all()
   best=x[...,3]==truth
   hard=(x[...,6]==1)&(x[...,7]==truth)
   ax=acc&best if real else acc&False
   wrong=acc&~ax
   for n in (4,8,10,12,16,24,32,48,64):
    u=n-1
    r=dict(condition=name,active=k,n=n,total=512)
    metrics=dict(install=acc[:,:,u],success=ax[:,:,u],bad=wrong[:,:,u],everBad=wrong[:,:,:n].any(2),hardUnique=x[:,:,u,6]==1,hardReject=x[:,:,u,6]==0,confident=x[:,:,u,4]>.99)
    if real:metrics.update(map=best[:,:,u],hardOK=hard[:,:,u])
    if n in (16,32):
     a=np.zeros((8,64,3))
     for i,l in zip(*np.where(acc[:,:,u])):
      a[i,l]=obs[name,k,n,i+6101,l]
     metrics.update(transfer=a[...,0],item=a[...,1])
     for i in range(8):
      for l in range(64):
       extra.append(dict(seed=i+6101,panel=l,condition=name,active=k,n=n,confidence=x[i,l,u,4],logEvidence=x[i,l,u,5],**{b:float(y[i,l])for b,y in metrics.items()}))
    for key,w in metrics.items():
     r[key]=w.mean()
     values[name,k,n,key]=w.astype(float)
     if key in ('success','transfer','map')and n in (8,16,32):
      if 0<r[key]<1:r.update(interval(twoway(w,r=2400),key))
      if k==1:delta.append(dict(condition=name,n=n,metric=key,**interval(twoway(w.astype(float)-values[name,0,n,key],r=2400),'delta')))
    r['precision']=r['success']/r['install']if r['install'] else ''
    out.append(r)
    if n in [8,16,32,64]and (real or k==1 or name=='unrelated'):
     print(name,k,n,*[round(r.get(b,-1),4)for b in ('map','success','bad','everBad','hardOK','transfer')])
 write('summary/mb.csv',out);write('summary/mb_delta.csv',delta);write('summary/mb_cases.csv',extra)
if __name__=='__main__':score()
