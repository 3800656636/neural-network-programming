from stats36 import *
def run():
 stats=[];individual=[];certificate=[];others=[];store={}
 for s in range(6201,6209):
  f=dict(np.load(f'raw/bridge30_{s}.npz'))
  addr=np.load(f'raw/terms_{s}.npz')['held'];v=np.load(f'data/words30/vault_{s}.npz')['held']
  truth=np.load(f'data/words30/truth_{s}.npz')['actual']
  gold=truth[np.bincount(addr*30+v,minlength=900).reshape(30,30).argmax(1)]
  G=np.load(f'data/words30/boundText_{s}.npz')['guard'];T=np.load(f'data/words30/boundText_{s}.npz')['rule']
  words=np.load(f'data/words30/language_{s}.npz')['words']
  for j,k,h,n,old,N,c,y,L,prior,pair in zip(*f.values()):
   ok=(y==gold).all()and c==1
   if old==2:
    def act(x):
     back=np.full(330,-1);back[x]=np.arange(30)
     return back[T[j,G[j,x][:,None],x[None]]]
    a,b=pair;Z=act(a);Y=act(b)
    diff=a!=b
    assert not (Z!=Y).any()
    assert (a==gold).all()or (b==gold).all()
    cert=dict(seed=s,panel=j,event=k,h=h,nSolutions=prior,difference=sum(diff),names=' '.join(words[a[diff]].tolist()),same=int((Z==Y).sum()),additional=N-n,pairs=len(set(map(tuple,L[n:N,:2]))),resolved=int(ok))
    certificate.append(cert)
   r=dict(seed=s,panel=j,event=k,h=h,original=n,cost=N,new=N-n,ok=int(ok),wrong=int(c==1 and not ok),stopped=int(c!=1),firstAmbiguous=int(old==2),within220=int(ok and N<=220),within300=int(ok and N<=300),within1000=int(ok and N<=1000))
   individual.append(r);store.setdefault((k,h),[]).append(r)
 for (k,h),group in store.items():
  a=np.array([r['cost']for r in group])
  tab=dict(event=k,h=h,n=len(a),median=np.median(a),p95=np.quantile(a,.95),peak=a.max())
  for key in list(group[0])[4:]:
   v=np.array([r[key]for r in group]).reshape(8,64)
   if key in ['ok','cost','within220']:tab.update(interval(twoway(v),key))
   else:tab[key]=v.mean()
  print(k,h,*[round(tab[k],6)for k in ['cost','firstAmbiguous','within220','within300','ok','wrong','p95','peak']])
  stats.append(tab)
 write('summary/L30_bridge.csv',stats);write('summary/L30_bridge_cases.csv',individual);write('summary/L30_bridge_proof.csv',certificate)
if __name__=='__main__':run()
