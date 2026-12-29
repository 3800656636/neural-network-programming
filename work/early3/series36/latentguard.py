from egate import *
def centers(x,k,seed):
 # No action labels. Lloyd iterations initialized with maximal spread.
 r=np.random.default_rng(seed);c=x[[r.integers(len(x))]]
 for _ in range(k-1):
  c=torch.cat([c,x[torch.cdist(x,c).min(1).values.argmax()][None]])
 for _ in range(40):
  a=torch.cdist(x,c).argmin(1)
  m=torch.stack([x[a==j].mean(0)if(a==j).any()else c[j]for j in range(k)])
  if (m-c).abs().max()<1e-6:break
  c=m
 return c
def qc(net,s,g):return net.guard(cat(obsfeat(s),one(g,5))).softmax(1)
def response(net,q):
 # Dry-run: fixed dispatch probes. The naming rule has access to control semantics, not to world guards.
 r=[]
 for a,b in [(1,2),(3,4),(4,1),(2,3)]:
  t=torch.full((len(q),),0)
  ac=net.choose(cat(q,one(t+a,5),one(t+b,5))).argmax(1)
  fl=net.flow(cat(q,one(t+1,2),one(t,5),one(t,8),one(t,5)))
  isend=fl[:,-2:].argmax(1)
  r.append(torch.stack([(ac==b)&~isend.bool(),(ac==a)&~isend.bool(),isend.bool()],1).float())
 return torch.stack(r,1).mean(1)
def getcodes(net,s,seed):
 pairs=tk(list(itertools.product(range(96),range(5))))
 use=(pairs[:,0]//4)%2==0
 v=qc(net,*pairs.T)
 u=v[use];res=response(net,u)
 # Mean hidden vectors with the same observable selection role.
 vc=centers(u,3,seed)
 out=centers(res,3,seed);which=torch.cdist(res,out).argmin(1)
 rc=torch.stack([u[which==k].mean(0) for k in which.unique()])
 return pairs,use,v,vc,rc
class Centroid(KeepSoft):
 def forward(self,s,t,p,c):
  v=self.guard(cat(obsfeat(s),one(t[:,0],5)));z=v.softmax(1)
  q=self.code[torch.cdist(z,self.code).argmin(1)]
  a=self.choose(cat(q,one(t[:,1],5),one(t[:,2],5)))
  b=self.flow(cat(q,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)))
  return cat(v,a,b)
@torch.inference_mode()
def intervention(net,reprs):
 # Frozen action and flow generalization across all legal continuations, sorted into the named control roles.
 rows=[]
 for role in range(3):
  actchoices=list(itertools.product(range(5),range(5))) if role<2 else [(0,0)]
  actions=tk(actchoices)
  idx=tk([(w,k,p,c)for w,k,p,c in itertools.product(range(2),range(1,6),range(8),range(5)) if c<k and (role<2 or w==0 and k==1)])
  w,k,p,c=idx.T
  done=(role!=2)&((role==1)|(w==0));last=done&(k==c+1)
  pt=(p+last.long()).clamp_max(7);ct=torch.where(last,0,c+done.long())
  for j in range(3):
   q=reprs[j][None]
   a=net.choose(cat(q.expand(len(actions),-1),one(actions[:,0],5),one(actions[:,1],5))).argmax(1)
   flow=net.flow(cat(q.expand(len(w),-1),one(w,2),one(k-1,5),one(p,8),one(c,5)))
   x,y,z=split(flow,[8,5,2])
   action=a==actions[:,int(role==0)];pc=(x==pt)&(y==ct)&(z==int(role==2))
   rows.append(dict(role=role,written=j,n=len(action)*len(pc),ac=float(action.float().mean()),flow=float(pc.float().mean()),joint=float(action.float().mean()*pc.float().mean())))
 return rows
@torch.inference_mode()
def run():
 data=task(4096);rows=[];audit={};intv=[]
 for s in S:
  m=load_machine(s)
  for src in ['softNoGuard','soft']:
   net=Centroid().eval()
   net.load_state_dict(torch.load(f'models/e1_{src}_{s}.pt',map_location='cpu',weights_only=True))
   pairs,train,v,cv,cr=getcodes(net,s,s)
   # Only now inspect correctness of role attribution against independent guard truth.
   q=guard(*pairs.T)
   audit[f'{s}_{src}_v']=v
   for mode,c in [('hard',torch.eye(3)),('cluster',cv),('functional',cr)]:
    labels=response(net,c).argmax(1)
    pred=labels[torch.cdist(v,c).argmin(1)]
    assert torch.isfinite(c).all()
    net.code=c
    result=evaluate(m,src,data,s,net)
    row=dict(seed=s,src=src,mode=mode,nHeld=int((~train).sum()),roles=int(len(labels.unique())),roleRead=float((pred[~train]==q[~train]).float().mean()),valid=float((result[:,0]<0).mean()),perm=' '.join(map(str,labels.tolist())))
    if len(labels.unique())==3:
     tests=intervention(net,c[labels.argsort()])
     for r in tests:intv.append(dict(seed=s,src=src,mode=mode,**r))
     row['write']=np.mean([r['joint']for r in tests if r['role']==r['written']])
     row['swapped']=np.mean([r['joint']for r in tests if r['role']!=r['written']])
    rows.append(row);audit[f'{s}_{src}_{mode}']=c
    print(row,flush=True)
 dump('summary/B_guard.csv',rows);dump('summary/B_guard_action.csv',intv)
 atomicnp('raw/B_guard.npz',pairs=pairs,train=train,**audit)
if __name__=='__main__':run()

