"""Check whether graph summaries are driven by the diagonal and whether the displaced cluster is predicted."""
from stats36 import *
def run():
 rows=[]
 for model in ['full','replace']:
  for s in range(4501,4504):
   z=np.load(f'raw/graph_{model}_{s}.npz')
   for name in ['site','others']:
    a,b,c=[z[f'{name}_{i}_count'] for i in ['discover','fit','test']]
    ok=a>=16
    eye=np.eye(len(a),dtype=bool)
    added=z[f'{name}_test_new']
    netloss=z[f'{name}_test_signed']
    lost=added-netloss
    assert (lost>=-1e-8).all()
    assert np.allclose(lost.sum(1),added.sum(1))
    total=added.sum(1)@c
    for target in ['new','lost','signed']:
     def y(k):
      v=z[f'{name}_{k}_new'];q=z[f'{name}_{k}_signed']
      return v if target=='new'else q if target=='signed'else v-q
     for subset in ['diag','off','all']:
      mask=(eye if subset=='diag'else ~eye if subset=='off'else np.ones_like(eye)) &ok[:,None]
      f,h,t=[y(i)[mask] for i in ['discover','fit','test']]
      features=np.stack([z[k][mask]for k in ['distance','cosine','cooccurrence','mi','sequence','incoming','outgoing']],axis=1)
      for how,x in [('base',[]),('static',list(features.T)),('action',[f]),('combined',list(features.T)+[f])]:
       d=np.stack([np.ones(len(h))]+x,axis=1)
       r=d@np.linalg.lstsq(d,h,rcond=1e-8)[0]
       den=((t-h.mean())**2).mean()
       r2=1-((r-t)**2).mean()/max(den,1e-16)
       rows.append(dict(model=model,seed=s,slot=name,measure=target,part=subset,basis=how,switched=total/c.sum(),
        fractionSelf=(added.diagonal()@c)/max(total,1),nonzero=np.count_nonzero(t),sd=t.std(),R2=r2 if t.std()>1e-8 else '',mae=abs(r-t).mean()))
 write('summary/B4_breakdown.csv',rows)
 keys=['model','slot','measure','part','basis']
 pool={}
 for r in rows:pool.setdefault(tuple(r[k]for k in keys),[]).append(r)
 avg=[]
 for kk,v in pool.items():
  a=dict(zip(keys,kk))
  a['defined']=sum(t['R2']!='' for t in v)
  for f in ['switched','fractionSelf','nonzero','sd','R2','mae']:
   a[f]=np.mean([i[f]for i in v])if f!='R2'or a['defined']==3 else ''
  avg.append(a)
 write('summary/B4_check.csv',avg)
if __name__=='__main__':run()
