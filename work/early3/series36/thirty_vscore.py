from stats36 import *
def run():
 out=[];blocks={};report=[];diff=[];cases=[]
 for s in range(6201,6209):
  truth=np.load(f'data/words30/truth_{s}.npz')['actual']
  rows=np.load(f'raw/terms_{s}.npz')['held']
  v=np.load(f'data/words30/vault_{s}.npz')['held']
  gold=truth[np.bincount(rows*30+v,minlength=900).reshape(30,30).argmax(1)]
  for ph in ['fresh','robust']:
   f=dict(np.load(f'raw/vcheck30_{ph}_{s}.npz'))
   for j,k,g,c,x,L in zip(*f.values()):
    ok=(x==gold).all()and c==1
    assert len(set(map(tuple,L[:g,[0,1,3]])))==g
    r=dict(phase=ph,seed=s,panel=j,method=k,cost=g,distinct=len(set(map(tuple,L[:g,:2]))),success=int(ok),wrong=int(c==1 and not ok),multiple=int(c==2),reject=int(c!=1),unfinished=int(c<0),noSolution=int(c==0))
    for n in (30,35,40,60,80,88,120,180,220):r[f'upto{n}']=int(g<=n and ok)
    out.append(r);blocks.setdefault((ph,k),[]).append(r)
    if r['wrong']or r['panel']==53 and s==6201 and k in ('ten2','ten3'):cases.append({**r,'misnamed':int((x!=gold).sum())})
 write('summary/L30_vcases.csv',out);write('summary/L30_issues.csv',cases)
 for (ph,k),w in blocks.items():
  a=np.array([v['cost']for v in w])
  r=dict(phase=ph,method=k,n=len(w),p50=np.median(a),p95=np.quantile(a,.95),max=a.max())
  for t in list(w[0])[4:]:
   x=np.array([v[t]for v in w]).reshape(8,64)
   if t in ('success','cost','upto88'):r.update(interval(twoway(x,r=2400),t))
   else:r[t]=x.mean()
  report.append(r)
  print(ph,k,*[round(r[l],5)for l in ['cost','p95','max','success','wrong','upto40','upto88']])
 write('summary/L30_vcheck.csv',report)
 for ph in ['fresh','robust']:
  for a,b,n in [('clean','diag40',40),('clean','random40',40),('clean','random88',88),('ten2','ten3',220),('near','nearRandom',88),('ten2','oldtenadaptive',220),('quarter2','oldquarteradaptive',220)]:
   if (ph,b)not in blocks:continue
   for q in ['cost','upto'+str(n)]:
    x,y=[np.array([r[q]for r in blocks[ph,k]]).reshape(8,64)for k in (a,b)]
    diff.append(dict(phase=ph,method=a,vs=b,metric=q,**interval(twoway(x-y),'delta')))
 write('summary/L30_vpairs.csv',diff)
if __name__=='__main__':run()
