from latentguard import *
def identify(net,u):
 # Distinguish exactly the three roles by a permitted one-tick continuation with pc=0.
 z=torch.zeros(len(u),dtype=torch.long)
 flow=net.flow(cat(u,one(z,2),one(z,5),one(z,8),one(z,5)))
 halt=flow[:,-2:].argmax(1).bool()
 a=net.choose(cat(u,one(z+1,5),one(z+2,5))).argmax(1)
 return torch.where(halt,2,(a==1).long())
class Repair(KeepSoft):
 def forward(self,s,t,p,c):
  v=self.guard(cat(obsfeat(s),one(t[:,0],5)));z=v.softmax(1)
  if self.method=='original':q=z
  elif self.method=='functional':q=self.code[identify(self,z)]
  else:q=self.code[torch.cdist(z,self.code).argmin(1)]
  a=self.choose(cat(q,one(t[:,1],5),one(t[:,2],5)))
  b=self.flow(cat(q,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)))
  return cat(v,a,b)
@torch.inference_mode()
def main():
 r=np.random.default_rng(710082);rows=[];out=[];stats=[];bank={}
 n=4096;t=programs(n,786011,r.integers(2,8,n));i=r.integers(96,size=n);im=emit(tk(i),772030)
 tr,ts=simulate(i,t);newtest=(t,im,i,tr,ts)
 for s in S:
  m=load_machine(s);net=Repair().eval()
  net.load_state_dict(torch.load(f'models/e1_softNoGuard_{s}.pt',map_location='cpu',weights_only=True))
  pairs,use,v,vc,rc=getcodes(net,s,s)
  u=v[use];names=identify(net,u)
  assert len(names.unique())==3
  c=torch.stack([u[names==j].mean(0)for j in range(3)])
  reps={'original':c,'functional':c,'nearest3':c,'centers3':vc}
  for k in [4,5,6,8,16]:reps['centers'+str(k)]=centers(u,k,s)
  # The following labels are used for post hoc evaluation only.
  y=guard(*pairs.T)
  for name,code in reps.items():
   net.method=name;net.code=code
   read=identify(net,v) if name in ('functional','original') else identify(net,code)[torch.cdist(v,code).argmin(1)]
   res=evaluate(m,'softNoGuard',newtest,s,net)
   p=float((res[:,0]<0).mean())
   ok=y[~use]==read[~use]
   rows.append(dict(seed=s,method=name,roles=len(identify(net,code).unique()),read=float(ok.float().mean()),held=len(ok),errors=int((~ok).sum()),full=p,codes=len(code)))
   bank[f'{s}_{name}']=code
  for rr in intervention(net,c):out.append(dict(seed=s,**rr))
  for k in range(3):
   sub=v[y==k]
   stats.append(dict(seed=s,role=k,n=len(sub),prototype=' '.join(map(str,c[k].tolist())),nearestVertex=' '.join(map(str,torch.bincount(sub.argmax(1),minlength=3).tolist())),canonicalRead=int((identify(net,sub)==k).sum()),retryRead=int((response(net,sub).argmax(1)==k).sum())))
 dump('summary/B_roles.csv',rows);dump('summary/B_roles_action.csv',out);dump('summary/B_roles_stats.csv',stats)
 atomicnp('raw/B_roles.npz',**bank)
 print(*rows[::3],sep='\n')
if __name__=='__main__':main()
