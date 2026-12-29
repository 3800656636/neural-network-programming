from stats36 import *
def score():
 out=[];groups={};deltas=[]
 for s in range(6201,6209):
  meta=np.load(f'data/words30/truth_{s}.npz')
  voc=np.load(f'data/words30/vault_{s}.npz')['held']
  addr=np.load(f'raw/terms_{s}.npz')['held']
  ref=meta['actual'][np.bincount(addr*30+voc,minlength=900).reshape(30,30).argmax(1)]
  source=dict(np.load(f'raw/fresh30_{s}.npz'))
  hist=dict(np.load(f'raw/resolve30_{s}.npz'))
  agree=hist['code'][hist['mode']=='active']
  assert (agree==ref).all()
  for j,k,g,c,x,L in zip(*source.values()):
   ok=(x==ref).all()
   assert len(set(map(tuple,L[:g,[0,1,3]])))==g
   if c==1:assert len(np.unique(x))==30
   v=dict(seed=s,panel=j,method=k,observed=g,distinct=len(set(map(tuple,L[:g,:2]))),ok=int(ok),wrong=int(c==1 and not ok),multiple=int(c==2),infeasible=int(c==0),unfinished=int(c<0))
   for l in (30,32,35,40,50,60,80,88,120,220):v['ok'+str(l)]=int(g<=l and ok)
   out.append(v);groups.setdefault(k,[]).append(v)
 write('summary/L30_fresh_cases.csv',out)
 table=[]
 for k,w in groups.items():
  a=np.array([v['observed']for v in w])
  r=dict(method=k,n=len(w),p50=np.median(a),p95=np.quantile(a,.95),max=a.max())
  for t in list(w[0])[3:]:
   x=np.array([v[t]for v in w]).reshape(8,64)
   if t in ('ok','observed','ok88'):r.update(interval(twoway(x,r=2500),t))
   else:r[t]=x.mean()
  table.append(r)
  print(k,*[round(r[q],5)for q in ('observed','p95','max','ok','wrong','ok40','ok88')])
 write('summary/L30_fresh.csv',table)
 for t,q,b in [('clean_clean','random40',40),('clean_clean','diag40',40),('clean_clean','random60',60),('clean_clean','random88',88),('ten_adaptive','ten_5',220),('ten_adaptive','ten_3',220),('quarter_adaptive','quarter_5',220)]:
  for label in ['ok'+str(b),'observed']:
   diff=np.array([v[label]for v in groups[t]])-np.array([v[label]for v in groups[q]])
   deltas.append(dict(method=t,ref=q,metric=label,**interval(twoway(diff.reshape(8,64)),'difference')))
 write('summary/L30_fresh_delta.csv',deltas)
if __name__=='__main__':score()
