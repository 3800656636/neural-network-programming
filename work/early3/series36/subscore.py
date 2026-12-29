from subset import *
import csv
def tab(file,rows):
 with open('summary/'+file+'.csv','w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
 rows=[]
 for r in range(12):
  z=np.load(f'raw/subset_{r}.npz')
  for j,(n,m,k) in enumerate(z['specs']):
   target=z[f'{j}_truth'];ok=target>=0
   a,b=z[f'{j}_a'],z[f'{j}_b']
   preds={method:z[f'{j}_{method}'] for method in z['methods']}
   e=Path(f'raw/strong_{j}.npz')
   if e.exists():
    more=np.load(e)
    preds.update({method:more[method][r] for method in more.files})
   rigid=Path(f'raw/rigid_{j}.npz')
   if rigid.exists():
    part=np.load(rigid);preds.update({method:part[method][r]for method in ('portfolio','exactCore')})
   for method,p in preds.items():
    assert len(np.unique(p))==int(n) and (p>=0).all() and (p<int(m)).all()
    right=(p==target)[ok]
    rows.append(dict(case=j,condition=k,n=int(n),m=int(m),available=int(ok.sum()),method=method,rep=r,frac=right.mean(),whole=int(right.all()),rms=np.sqrt(phi(a,b,p)),chance=1/int(m)))
 tab('C1_subset_seed',rows)
 grp=[]
 for j,(n,m,k) in enumerate(z['specs']):
  sub=[v for v in rows if v['case']==j]
  row=[k,n,m]
  for method in dict.fromkeys(v['method'] for v in sub):
   ll=[v for v in sub if v['method']==method]
   a=[v['frac'] for v in ll]
   val={k:ll[0][k]for k in list(ll[0])[:6]}
   grp.append(dict(**val,replicas=len(ll),**{k:np.mean([u[k]for u in ll]) for k in ('frac','whole','rms','chance')},sd=np.std(a,ddof=1)))
   row.append(round(np.mean(a)*100,1))
  print(*row)
 tab('C1_subset',grp)
if __name__=='__main__':main()


