from stats36 import *
def run():
 records=[];agg={}
 by={}
 for s in range(6201,6209):
  tt=dict(np.load(f'raw/complete30_{s}.npz'))
  truth=np.load(f'data/words30/truth_{s}.npz')['actual']
  rows=np.load(f'raw/terms_{s}.npz')['held']
  v=np.load(f'data/words30/vault_{s}.npz')['held']
  gold=truth[np.bincount(rows*30+v,minlength=900).reshape(30,30).argmax(1)]
  for j,k,n,c,a,b in zip(*(tt[key]for key in ['panel','kind','budget','count','code','witness'])):
   if c==2:assert (a!=b).any()
   r=dict(seed=s,panel=j,kind=k,n=n,unique=int(c==1),correct=int(c==1 and (a==gold).all()),ambiguous=int(c==2),unfinished=int(c<0),infeasible=int(c==0),wrong=int(c==1 and (a!=gold).any()))
   records.append(r)
   agg.setdefault((k,n),[]).append(r)
 write('summary/L30_exact_cases.csv',records)
 all=[]
 for (k,n),data in agg.items():
  x=np.array([v['correct']for v in data]).reshape(8,64)
  by[k,n]=x
  row=dict(kind=k,n=n,total=512,**interval(twoway(x),'success'),**{q:np.mean([v[q]for v in data])for q in ('ambiguous','wrong','unfinished','infeasible')})
  all.append(row);print(k,n,*[round(row[q],5)for q in ('success','ambiguous','wrong','unfinished','infeasible')])
 write('summary/L30_exact.csv',all)
 write('summary/L30_exact_pairs.csv',[dict(method=k,n=n,**interval(twoway(by[k,n]-by['random',n]),'advantage'))for k,n in [('diag',40),('diag',50),('diag',60),('active',88)]])
if __name__=='__main__':run()
