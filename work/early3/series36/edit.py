# H3: reversible, scoped edits of toy motion programs, and error localization by withheld behavior.
from library import *
def locate(seed=80804,n=1024):
 data=np.load('data/frozen_library.npz')
 T=data['machines'][0];Z=data['simulator'];r=np.random.default_rng(seed)
 orig=r.integers(V,size=(3*n,5),dtype='uint8');bad=orig.copy();pos=r.integers(5,size=3*n)
 j=np.arange(3*n)
 bad[j,pos]=(bad[j,pos]+r.integers(1,V,size=len(j)))%V
 truth=execute_lib(Z,orig);keep=np.where((execute_lib(Z,bad)!=truth).any(1))[0][:n];assert len(keep)==n
 base,bad,oracle,pos=[m[keep]for m in [orig,bad,truth,pos]]
 x=r.random((n,96)).argsort(1)[:,:8];y=np.take_along_axis(oracle,x,1)
 # Search only the corrupted tape or one substitution away from it.
 edits=np.repeat(bad[:,None,:],1+5*(V-1),axis=1)
 for k in range(5):edits[:,1+k*15:1+(k+1)*15,k]=(bad[:,k,None]+np.arange(1,16))%V
 result=execute_lib(T,edits)
 rows=[];trace={}
 for policy in ['active','random']:
  status=np.zeros((n,9,7));query=np.full((n,8),-1)
  choices=np.zeros((n,9,5),dtype='uint8')
  for i in range(n):
   prev=result[i];satisfies=np.arange(len(prev))
   for xi,yi in zip(x[i],y[i]):satisfies=satisfies[prev[satisfies,xi]==yi]
   assert len(satisfies)
   order=np.setdiff1d(A,x[i]);r.shuffle(order)
   for u in range(9):
    v=satisfies[0];key=edits[i,v];choices[i,u]=key
    changed=key!=bad[i]
    fix=prev[v]==oracle[i]
    unaffected=prev[0]==oracle[i]
    status[i,u]=[changed.any(),changed[pos[i]],np.array_equal(base[i],key),np.all(fix),fix.mean(),np.all(fix|~unaffected),len(satisfies)]
    if u==8 or len(satisfies)==1:continue
    if policy=='active':
     pred=prev[satisfies];bins=np.bincount((pred+np.arange(96)*96).ravel(),minlength=96**2).reshape(96,96)
     j=(bins**2).sum(1).argmin()
     if np.min((bins**2).sum(1))==len(satisfies)**2:continue
    else:j=order[u]
    query[i,u]=j
    satisfies=satisfies[prev[satisfies,j]==oracle[i,j]]
  for j,m in enumerate(status.mean(0)):rows.append(dict(policy=policy,round=j,n=n,detected=m[0],location=m[1],source=m[2],function=m[3],outputs=m[4],unaffected=m[5],candidates=m[6],queries=(query[:,:j]>=0).sum(1).mean()))
  trace[policy+'_status']=status;trace[policy+'_query']=query;trace[policy+'_choices']=choices
 dump('summary/H3_repair.csv',rows)
 atomicnp('raw/H3_repair.npz',**trace,correct=base,installed=bad,address=pos,demos=x)
 print(rows[0],rows[8],rows[-1])
@torch.inference_mode()
def bounded():
 scores=[];states=A.astype(int)
 # Allow an operator to change the contact-only speed action. No permission is granted to change other branches.
 normal=np.array([1,4,1,0,1]);desired=np.array([1,3,1,0,1])
 # Policy is an external caller flag, scope rule, and strict grammar, not a learned capability.
 def decide(actor,token):
  return actor=='maintainer' and (token==normal).all() and token[1] in [3,4] or (actor=='maintainer' and np.array_equal(token,desired))
 def apply(machine,p):
  return rollout(machine,states,np.tile(tape([p]),(NS,1,1)))
 calls=[(a,np.array(p)) for p in itertools.product(range(4),range(5),range(5),range(2),range(1,6)) for a in ('reader','maintainer')]
 bad=[p for a,p in calls if a=='reader' or not ((p==normal).all() or (p==desired).all())]
 valid=sum(decide(a,p)for a,p in calls)
 assert valid==2
 stopVariants=np.array([[4,i,j,0,1]for i in range(5)for j in range(5)if i+j>0])
 for s in S:
  m=load_machine(s);snap={k:digest(v)for k,v in m.items()}
  old=apply(m,normal);new=apply(m,desired);undo=apply(m,normal)
  target=guard(tk(states),tk(np.ones(NS)))==1;target=target.numpy()
  assert target.sum()==4
  agree=(old==new).all((0,2))
  off=(new[0,:,1]==3)&(new[0,:,0]%2==0)
  # Harmless out-of-format STOP fields. Measure action corruption with and without canonicalization.
  body=np.tile(STOP,(len(stopVariants),8,1));body[:,0]=stopVariants
  st=np.zeros(len(body),int)+46
  raw=rollout(m,st,body)[0];body[:,0]=STOP
  clean=rollout(m,st,body)[0]
  assert all(snap[k]==digest(v)for k,v in m.items())
  scores.append(dict(seed=s,attempts=len(calls),invalid=len(bad),accepted=valid,unauthAccepted=sum(decide(a,p) for a,p in calls if a=='reader'),scopeAccepted=sum(decide(a,p) and not np.array_equal(p,normal) and not np.array_equal(p,desired) for a,p in calls),contact=int(target.sum()),suppressed=off[target].mean(),others=agree[~target].mean(),rollback=(undo==old).all((0,2)).mean(),stopVariants=len(clean),rawActionError=(raw[:,1]!=0).sum(),rawStateError=(raw[:,0]!=st).sum(),normalizedError=(clean[:,0]!=st).sum()))
 dump('summary/H3_scope.csv',scores);print(scores[0])
if __name__=='__main__':locate();bounded()
