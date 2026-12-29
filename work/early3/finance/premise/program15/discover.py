from backbone import *
from scipy.stats import rankdata
from scipy.optimize import linear_sum_assignment
import csv,json,itertools
D=np.load('windows.npz')
names=[f'{a}_{i}_both'for i in (91,92) for a in archs]
def save(name,rows):
 with open(name+'.csv','w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def netof(n):
 net=make(n);net.load_state_dict(torch.load('A_'+n+'_plain.pt',weights_only=True,map_location=device))
 return net.eval().requires_grad_(False)
def trace(net,x,horizon=4):
 h=net.encode(T(x));m=net.empty(T(x));ms=[m.flatten(1,2)];vs=[]
 for i in range(horizon):
  m,a=net.step(h,m);ms.append(m.flatten(1,2));vs.append(a.flatten(1,2))
 return h,torch.stack(ms,1),torch.stack(vs,1)
def d2(x,c):return (x*x).sum(-1,keepdim=True)+c.square().sum(-1)-2*x@c.T
def km(x,k,seed):
 torch.manual_seed(seed);best=1e10
 for _ in range(3):
  c=x[torch.randperm(len(x),device=device)[:k]]
  for j in range(32):
   w=(d2(x,c).argmin(1)[:,None]==torch.arange(k,device=device)).float()
   c=w.T@x/w.sum(0)[:,None].clamp_min(1)
  err=float(d2(x,c).min(1).values.mean())
  if err<best:best=err;out=c
 return out
def ari(a,b,k):
 m=np.bincount(a*k+b,minlength=k*k).reshape(k,k)
 def pairs(x):return (x*(x-1.)).sum()/2
 l,r=pairs(m.sum(0)),pairs(m.sum(1));exp=l*r/pairs(np.array([m.sum()]))
 return (pairs(m)-exp)/max((l+r)/2-exp,1e-8)
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),1e-8)
def ranks(x):
 a=rankdata(x,axis=0);return norm(a-a.mean(0))
stats='累计收益 日波动 末日收益 近期波动变化 均值偏离 符号交替 极端幅度 前后动量差 连涨连跌偏向'.split()
def obs(x):
 return np.stack([x.sum(1),x.std(1),x[:,-1],x[:,-5:].std(1)-x[:,:-5].std(1),x[:,-1]-x.mean(1),(x[:,1:]*x[:,:-1]<0).mean(1),abs(x).max(1),x[:,10:].sum(1)-x[:,:10].sum(1),np.sign(x).sum(1)],1)
def soft(x,c,t):return (-d2(x,c)/t).softmax(-1).mean(-2)
def profile(net,x,c,slot,t):
 h,m,v=trace(net,x)
 k=len(c);ids=d2(v[:,:3],c).argmin(-1)
 freq=ar((ids[:,:,:,None]==torch.arange(k,device=device)).float().mean((1,2)))
 base=soft(v[:,2],c,t);out=net.read(m[:,3].reshape(-1,2,2,net.d))
 A=[];R=[];eff=[];counts=[]
 for j in range(k):
  mask=ids[:,1]==j;present=mask.any(1)
  u=m[:,2].clone();u[:,int(slot[j])]=c[j]
  off=torch.where(mask[:,:,None],m[:,1],m[:,2])
  def effect(z):
   mm,p=net.step(h,z.reshape(-1,2,2,net.d))
   return soft(p.flatten(1,2),c,t)-base,(net.read(mm)-out).mean(1)*100
  a,ab=effect(u);r,rb=effect(off)
  A.append(ar(a.mean(0)));R.append(ar(r[present].sum(0)/present.sum().clamp_min(1)))
  eff.append(ar(torch.cat([ab.mean(0),rb[present].sum(0)/present.sum().clamp_min(1)])))
  counts.append(int(present.sum()))
 return dict(freq=freq,add=np.array(A),remove=np.array(R),bp=np.array(eff),support=np.array(counts),corr=ranks(freq).T@ranks(obs(x)))
@torch.inference_mode()
def run():
 rows=[];cand=[]
 for n in names:
  net=netof(n);v=trace(net,D['dev'])[2][:,:3];x=v.flatten(0,2);N=len(x)//2
  sol=[]
  for k in [8,12,16,20,24]:
   ids=[ar(d2(x,km(y,k,42+i)).argmin(1)) for i,y in enumerate([x[:N],x[N:]])]
   val=ari(*ids,k);c=km(x,k,121);z=d2(v,c).argmin(-1)
   counts=np.bincount(ar(z).ravel(),minlength=k)
   cand.append(dict(net=n,k=k,ari=val,min_count=int(counts.min())))
   sol.append((val,k,c,z,counts))
  top=max(s[0]for s in sol)
  st,k,c,z,counts=max((s for s in sol if s[0]>=top-.12 and s[4].min()>=30),key=lambda s:s[1],default=max(sol,key=lambda s:s[0]))
  freq2=np.stack([np.bincount(ar(z[:,1,j]),minlength=k)for j in range(4)],1)
  slot=freq2.argmax(1);sub=np.argsort(-freq2.sum(1))[:12];sub=sub[freq2.sum(1)[sub]>10]
  temp=float(d2(v,c).topk(2,largest=False).values.diff(dim=-1).median().clamp_min(.01))
  info=dict(c=ar(c),slot=slot,temp=temp,sub=sub)
  for tag in ['dev','val','main']:
   a=profile(net,D[tag],c,slot,temp);info.update({tag+'_'+b:v for b,v in a.items()})
  np.savez_compressed(n+'.npz',**info)
  print(n,k,st,sub,slot[sub],flush=True)
  for j in range(k):
   r=info['dev_corr'][j];i=abs(r).argmax()
   rows.append(dict(net=n,id=j,active=int(j in sub),slot=slot[j],freq=info['dev_freq'][:,j].mean(),attribute=stats[i],dev=r[i],val=info['val_corr'][j,i],main=info['main_corr'][j,i],suppressed_windows=info['main_support'][j],add_next=np.linalg.norm(info['main_add'][j]),disable_next=np.linalg.norm(info['main_remove'][j]),add_mu_bp=info['main_bp'][j,0],add_scale_bp=info['main_bp'][j,1],disable_mu_bp=info['main_bp'][j,2],disable_scale_bp=info['main_bp'][j,3]))
 save('units',rows);save('resolution',cand)
if __name__=='__main__':run()
