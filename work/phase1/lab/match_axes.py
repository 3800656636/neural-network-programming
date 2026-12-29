"""Two pre-specified graph matches. 1) language-only lift / lower temporal motif;
2) dictionary of SIX hardware-coordinate words constructed on a separate unpaired set of robot states.
The semantic solver never reads the hidden permutation or the held-out recordings.
"""
from offline_stats import *
import itertools
def lexicon():
 import pyarrow.parquet as pq
 tab=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index'],filters=[('episode_index','<',35)])
 e=tab['episode_index'].to_numpy();f=tab['frame_index'].to_numpy()
 s=np.stack(tab['observation.state'].to_numpy())
 rows=[]
 for i in range(35):
  pose=s[e==i][1::4]
  if len(pose)<4:continue
  n=len(pose)-3
  rows.append(np.c_[np.full(n,i),np.arange(n),np.diff(pose[2:,:3],axis=0),pose[3:,6]-.5])
 return np.vstack(rows)
def moments(a):
 # Directed edges to four phase nodes of the binary-mode graph, before/after engagement and disengagement.
 V=a[:,2:5];b=a[:,-1]>0
 scale=np.sqrt(np.mean(V**2,axis=0)).clip(1.e-9)
 V=V/scale
 event=[]
 ids=a[:,0]
 for i in np.unique(ids):
  s=V[ids==i];u=b[ids==i]
  for j in range(4,len(s)-3):
   if u[j]==u[j-1] or u[j]!=u[j+1]or u[j-1]!=u[j-2]:continue
   event.append((i,int(u[j]),s[j-4:j].mean(0),s[j:j+4].mean(0)))
 mat=[]
 for i in np.unique(ids):
  h=np.zeros((4,4))
  for ep,up,before,after in event:
   if ep!=i:continue
   j=0 if up else 2
   h[j]+=np.r_[before,1.];h[j+1]+=np.r_[after,1.]
  mat.append(h)
 return np.stack(mat)
def mean(x):
 u=x.sum(0)
 return (u[:,:3]/np.maximum(u[:,3:],1.)).T
def candidates():
 for order in itertools.permutations(range(3)):
  for signs in itertools.product([-1.,1.],repeat=3):
   yield np.eye(3)[:,order]*signs
def decide(physical,native):
 # Language prior over directed switch relations. Approach from above, lift after grip and retreat after release.
 motif=np.array([-1.,1.,-1.,1.])
 scores=native@motif
 j=int(abs(scores).argmax())
 lift=np.zeros(3);lift[j]=1 if scores[j]>0 else -1
 # Frobenius graph distance, with global rescaling. No point correspondences.
 Q=np.stack(list(candidates()))
 target=physical/np.linalg.norm(physical)
 source=native/np.linalg.norm(native)
 cost=((Q.transpose(0,2,1)@source-target)**2).sum((1,2))
 return lift,Q[cost.argmin()],scores,cost
def run():
 P=moments(lexicon());N=moments(np.load(M/'anonymous_motion.npy'))
 a,b=mean(P),mean(N);lift,H,scores,c=decide(a,b)
 rng=np.random.default_rng(25226);est=[]
 for _ in range(1000):
  l,h,*_=decide(mean(P[rng.choice(len(P),len(P))]),mean(N[rng.choice(len(N),len(N))]))
  est.append([int(np.array_equal(l,lift)),int(np.array_equal(h,H)),*[int(np.array_equal(h[:,i],H[:,i]))for i in range(3)]])
 out=dict(physical_edges=a,native_edges=b,reference_switch_count=P.sum(0)[:,3],native_switch_count=N.sum(0)[:,3],lift=lift,transform=H,language_scores=scores,permutations=48,cost=c,replication=np.mean(est,0))
 dump(M/'match_axes.json',out)
 print('Locked temporal graph and signed assignment, score separately.')
if __name__=='__main__':run()
