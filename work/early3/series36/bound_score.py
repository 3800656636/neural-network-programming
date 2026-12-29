from stats36 import *
from frozen_numpy import *
def run():
 rows=[];check=[];book={}
 for s in range(6201,6209):
  f=dense(f'raw/bound30_{s}.npz')
  secret=dense(f'data/words30/boundHidden_{s}.npz')
  d=dense(f'models/letters_{s}.npz');m=dense(f'models/terms_{s}.npz')
  truth=np.load(f'data/words30/truth_{s}.npz')['actual']
  sensor_id=np.load(f'raw/terms_{s}.npz')['held']
  label=np.load(f'data/words30/vault_{s}.npz')['held']
  order=np.bincount(sensor_id*30+label,minlength=900).reshape(30,30).argmax(1)
  gold=truth[order]
  assert (order[f['inputID']]==secret['ix']).all()
  vectors=secret['v'][order]
  err=np.linalg.norm(vectors-execute(m['write'],d),axis=1)
  sep=np.linalg.norm(vectors[:,None]-vectors[None],axis=-1)
  sep=np.min(sep+np.eye(30))
  margin=sep/2-.144-err.max()-.0001
  assert margin>0
  check.append(dict(seed=s,observed=f['inputID'].size,correct=1.,delta=err.max(),minimum=sep,margin=margin))
  for j,(i,k,h,cost,n,z,code) in enumerate(zip(*(f[x]for x in ['panel','event','h','cost','distinct','accepted','code']))):
   ok=int(z==1 and (code==gold).all());wrong=int(z==1 and not ok)
   accepted=f['trace'][j,:cost]
   assert (accepted>=0).all() and cost<=300
   # Program denominator uses abstention as failure. Distinct feedback decisions and physical observations both count.
   r=dict(seed=s,panel=i,event=k,h=h,cost=cost,distinct=n,correct=ok,wrong=wrong,rejected=int(z!=1),budget=int(z==-2),withinCost=min(cost,220),within=int(ok and cost<=220),withinWrong=int(wrong and cost<=220))
   rows.append(r);book.setdefault((k,h),[]).append(r)
 write('summary/L30_bound_cases.csv',rows);write('summary/L30_bound_audit.csv',check)
 tab=[]
 for (k,h),w in book.items():
  bound=min(1.,(220//int(h))*29/(91.**int(h)))if k!='concentrated'else ''
  a=np.array([v['cost']for v in w])
  r=dict(event=k,h=h,N=len(a),median=np.median(a),p95=np.quantile(a,.95),max=a.max(),guarantee=bound)
  for name in list(w[0])[4:]:
   x=np.array([q[name]for q in w]).reshape(8,64)
   if name in ['cost','within','correct']:r.update(interval(twoway(x),'%s'%name))
   else:r[name]=x.mean()
  print(k,h,*[round(r[y],5)for y in ['cost','p95','max','within','withinWrong','correct','wrong','rejected']],flush=True)
  tab.append(r)
 write('summary/L30_bound.csv',tab)
if __name__=='__main__':run()
