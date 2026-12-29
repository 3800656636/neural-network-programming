from discover import *
def graph(x):
 b=norm(x.T).T;g=b@b.T;a=g[~np.eye(len(g),dtype=bool)]
 g=(g-a.mean())/max(a.std(),1e-6);np.fill_diagonal(g,0);return g
def corr(B,A,p):
 g=A[p[:,:,None],p[:,None,:]];mask=~np.eye(len(B),dtype=bool)
 v=g[:,mask];v=v-v.mean(1,keepdims=True)
 return norm(v.T).T@norm(B[mask])
def search(B,A,seed):
 rng=np.random.default_rng(seed);K=len(B);M=len(A)
 # Candidate subgraphs by batched hill-climbing, optimizing cosine edge correlation.
 p=np.array([rng.choice(M,K,replace=False)for _ in range(96)])
 score=corr(B,A,p)
 for t in range(75):
  i=int(rng.integers(K));new=p.copy()
  z=A[p[:,:,None],p[:,None,:]]
  prev=z[:,i,:]
  v=A[:,p].transpose(1,0,2).copy();v[:,:,i]=0
  sm=z.sum((1,2))[:,None]+2*(v.sum(2)-prev.sum(1)[:,None])
  ss=(z*z).sum((1,2))[:,None]+2*((v*v).sum(2)-(prev*prev).sum(1)[:,None])
  prod=(z*B).sum((1,2))[:,None]+2*((v*B[i]).sum(2)-(prev*B[i]).sum(1)[:,None])
  best=prod/np.sqrt((ss-sm**2/(K*(K-1))).clip(1e-9))
  best[np.arange(len(p))[:,None],p]=-np.inf
  new[:,i]=best.argmax(1)
  if t%4==0:
   j=int(rng.integers(K));new=p.copy();new[:,[i,j]]=new[:,[j,i]]
  cand=corr(B,A,new);win=cand>score;p[win]=new[win];score[win]=cand[win]
 j=score.argmax();return score[j],p[j]
def flow(E,C):
 torch.manual_seed(155);d=C.shape[1];K=len(C)
 u,s,_=np.linalg.svd(E-E.mean(0),full_matrices=False)
 a=T(np.pad((u*s)[:,:d],((0,0),(0,max(0,d-K)))));a=a/a.std()
 b=T(C-C.mean(0));b=b/b.std()
 f=nn.Sequential(nn.Linear(2*d+1,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,d)).to(device)
 o=torch.optim.AdamW(f.parameters(),lr=.005)
 for _ in range(180):
  x=a+.08*torch.randn_like(a);t=torch.rand((K,1),device=device);z=(1-t)*x+t*b
  loss=(f(torch.cat([z,x,t],1))-(b-x)).square().mean()
  o.zero_grad();loss.backward();o.step()
 with torch.no_grad():
  z=a
  for i in range(16):z=z+f(torch.cat([z,a,torch.full_like(a[:,:1],i/16)],1))/16
  return ar(-torch.cdist(z,b).square()/d)
@torch.inference_mode()
def feedback(n,a):
 net=netof(n);h,m,v=trace(net,D['dev']);y=T(D['y']);c=T(a['c'])
 def ll(z):return nll(net.read(z.reshape(-1,2,2,net.d)),y).mean(1)
 base=ll(m[:,3]);cost=[]
 for j,s in enumerate(a['slot']):
  u=m[:,2].clone();u[:,s]=c[j];new=net.step(h,u.reshape(-1,2,2,net.d))[0]
  cost.append(ar(ll(new)-base))
 return np.array(cost).T
def balance(z):
 p=np.exp((z-z.max(1,keepdims=True)).clip(-24,0))
 for _ in range(40):p/=p.sum(1,keepdims=True);p/=p.sum(0,keepdims=True)
 return p/p.sum(1,keepdims=True)
def run():
 L=np.load('lex.npz');E=L['c'];A=graph(E);rows=[];store={}
 refs=L['refs'];R=L['R']
 hi=R[np.isin(refs,'剧烈 动荡 加剧 猛烈 大幅'.split())].mean(0)
 lo=R[np.isin(refs,'温和 平缓 平静 稳定 平稳'.split())].mean(0)
 for n in names:
  a=np.load(n+'.npz');C=a['c'];B=graph(C);k=len(C)
  trials=[search(B,A,77+i) for i in range(10)]
  sc,p=max(trials,key=lambda x:x[0]);repeat=np.mean([v==p for _,v in trials],0)
  dist=flow(E[p],C);P=balance(3*dist.astype(float));cost=feedback(n,a)
  for it in range(4):
   ref=P.copy()
   for step in range(45):
    h=a['dev_freq']@P.T;err=(h/h.sum(0,keepdims=True).clip(1e-8)).T@cost
    q=balance(np.log(ref+1e-9)-.65*err/err.std(1,keepdims=True).clip(1e-5))
    P=.5*(q+P)
  dest=linear_sum_assignment(-P)[1]
  store[n]=dict(graph=p.tolist(),prob=P.tolist(),final=dest.tolist(),correlation=float(sc))
  for j,t in enumerate(dest):
   rows.append(dict(net=n,unit=t,nomination=L['labels'][p[j]],group=p[j],stability=repeat[j],flow=int(dist[j].argmax()),initial=j,edge_corr=sc,polarity=E[p[j]]@(hi-lo),val_vol=a['val_corr'][t,1],main_vol=a['main_corr'][t,1]))
  print(n,round(float(sc),3),repeat.mean(),sum(dest==np.arange(k)),flush=True)
 save('nominations',rows);Path('alignment.json').write_text(json.dumps(store))
if __name__=='__main__':run()
