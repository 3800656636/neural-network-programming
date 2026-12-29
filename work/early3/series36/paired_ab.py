from stats36 import *
def crossed(d):
 a,ct=np.unique(d.T,axis=0,return_counts=True)
 n,m=d.shape
 g=np.random.default_rng(912420)
 r=g.multinomial(n,np.ones(n)/n,6000)/n
 s=g.multinomial(m,ct/m,6000)
 vals=((s@a/m)*r).sum(1)
 return np.quantile(vals,[.025,.975])
def nested(d):
 g=np.random.default_rng(376620)
 n,m=d.shape
 names=g.integers(n,size=(6000,n))
 vals=np.zeros_like(names,dtype=float)
 for i in range(n):
  v,p=np.unique(d[i],return_counts=True)
  ix=names==i
  vals[ix]=g.multinomial(m,p/m,ix.sum())@v/m
 return np.quantile(vals.mean(1),[.025,.975])
def entry(X,Y,cluster):
 d=X.astype('i1')-Y.astype('i1')
 lo,hi=cluster(d)
 return dict(x=X.mean(),ref=Y.mean(),mean=d.mean(),lo=lo,hi=hi,better=(d.mean(1)>0).sum(),worse=(d.mean(1)<0).sum(),ties=(d.mean(1)==0).sum())
def run():
 m=range(4521,4526)
 state={v['name']for v in read('summary/A.csv')if v['panel']=='strongA'}
 a={k:np.stack([np.load(f'raw/strongA/{k}_{s}.npz')['trace'][:,:,2]for s in m])for k in state}
 rows=[]
 for j in (8,16):
  for name in sorted(a):
   for ref in ['p_noGate','full','state','tiedAtt']:
    if name==ref:continue
    rows.append(dict(length=j,name=name,vs=ref,**entry(a[name][:,:j].all(1),a[ref][:,:j].all(1),crossed)))
 write('summary/A_strong_pair.csv',rows)
 rows=[]
 for name in ['tiedAtt','threeAtt','p_noGate','state','replace','full']:
  v={k:np.stack([np.load(f'raw/matched_{name}_{s}.npz')[k].all(0)for s in m])for k in ['r-1_0','r0_0','r2_2','r0_2','r2_0','r-1_2']}
  for one,two in [('r0_0','r-1_0'),('r0_0','r2_0'),('r2_2','r0_2'),('r2_2','r-1_2'),('r0_0','r2_2')]:
   rows.append(dict(model=name,setting=one,vs=two,**entry(v[one],v[two],nested)))
 write('summary/B3_address_pair.csv',rows)
if __name__=='__main__':run()
