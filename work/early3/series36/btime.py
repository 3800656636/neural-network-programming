from atrain import *
from relate import agg
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
torch.set_num_threads(1)
def stimuli(n,seed):
 st=states(n,seed);q=commands(n,seed+1)[0]
 x,c=encode(*st,q);ref=world(*st,q);sel=st[0]==q[:,:1]
 v=(st[2]-st[1]+4)%8-4;tar=(ref-st[2]+4)%8-4
 def num(u):return (u+2-(u>0).int())[sel].numpy()
 ys=(num(v),num(tar),q[:,1].numpy(),st[2][sel].numpy(),ref[sel].numpy())
 return x,c,sel,ref,ys
def measure(X,Z,Y,V):
 X=X.astype(float);Z=Z.astype(float);mu=X.mean(0);X-=mu;Z-=mu
 A=X.T@X;ev=np.linalg.eigvalsh(A)
 D=Z@np.linalg.solve(A+np.eye(len(A))*.001*np.trace(A)/len(A),X.T)
 idx=cdist(Z[:384],X,metric='sqeuclidean').argmin(1)
 out={'effectiveRank':ev.sum()**2/np.dot(ev,ev)}
 for k,y,t in zip(['speedDir','desired','op','position','answer'],Y,V):
  dummy=np.eye(y.max()+1)[y]
  guess=D@dummy+dummy.mean(0)
  out[k+'Lin']=(guess.argmax(1)==t).mean()
  out[k+'NN']=(y[idx]==t[:len(idx)]).mean()
 return out
def ck(a,b):
 a=a-a.mean(0);b=b-b.mean(0)
 return np.sum((a.T@b)**2)/(np.linalg.norm(a.T@a)*np.linalg.norm(b.T@b))
def adjusted(x,y):
 def w(v):
  counts=np.bincount(v.astype(int))
  return (counts*(counts-1)).sum()
 xy=w(x*32+y);u,v=w(x),w(y);m=len(x)*(len(x)-1);z=u*v/m
 return (xy-z)/(.5*(u+v)-z+1e-10)
@torch.inference_mode()
def run():
 n=2048;t=1024
 X,C,M,E,Y=stimuli(n,26287111);Z,D,N,R,V=stimuli(t,26288191)
 x=torch.cat([X,Z]);c=torch.cat([C,D]);mask=torch.cat([M,N])
 rows=[];paired=[];ws={};select=['state','dual','hierarchy','full','competition','replace','dim8','dim16','dim32','dim64','noForce','shared','noGate']
 for s in S:
  for name in select:
   if not Path(mpath('ring',name,s)).exists():continue
   for j in [32,128,512,1024,2048,0]:
    if not Path(mpath('ring',name,s,j)).exists():continue
    net=getnet(name,s,j=j)
    logits,p,h=net(x,c,trace=True)
    score=(logits[n:].argmax(2)==R).all(1).float().mean().item()
    for i in range(3):
     v=p[:,i][mask].numpy()
     y=measure(v[:n],v[n:],Y,V)
     rows.append(dict(name=name,seed=s,trained=j or 2400,tick=i+1,dim=net.d,exact=score,**y))
     if not j:
      # All slots, partitioned by a K-means on discovery data only. The labels in probes are never used to cluster.
      m=p[:,i].flatten(0,1).numpy()
      a,_=kmeans2(m[:n*4],32,minit='++',iter=20,seed=40000+s)
      W=m[n*4:];labels=cdist(W,a).argmin(1)
      ws[name,s,i]=(W,labels)
   print(s,name,len(rows),flush=True)
 rng=np.random.default_rng(91937)
 for (a,s,i),(u,y) in ws.items():
  for (b,t,j),(v,z)in ws.items():
   if i!=j or (a,s)>=(b,t) or (a!=b and s!=t):continue
   r=rng.permutation(len(v))
   paired.append(dict(name=a,other=b,seed=s,seed2=t,tick=i+1,cka=ck(u,v),randomCKA=ck(u,v[r]),ari=adjusted(y,z),randomARI=adjusted(y,z[r])))
 dump('summary/B2_seed.csv',rows)
 dump('summary/B2.csv',agg(rows,['name','trained','tick'],list(rows[0])[4:]))
 dump('summary/B2_matched.csv',paired)
 dump('summary/B2_repro.csv',agg(paired,['name','other','tick'],list(paired[0])[5:]))
if __name__=='__main__':run()

