"""Offline gripper mode checks on real robot data, using completed (past) chunks only."""
from models import *
from field import real_model,field
from field_switch import twostate
from scipy.stats import rankdata
def auc(x,y):
 m=int(y.sum());n=len(y)-m
 if m*n==0:return None
 return float((rankdata(x)[y].sum()-m*(m+1)/2)/(n*m))
@torch.inference_mode()
def extract():
 m=real_model()
 for start in range(0,100,10):
  f=M/f'fieldmean_{start}.npz'
  if f.exists():continue
  X,A,I=field(range(start,start+10))
  store=[]
  for x,a in zip(X.split(12),A.split(12)):
   z=a.clone();z[:,-1]=0
   p,v,*_=m(x[:,:3],a);q,h,*_=m(x[:,:3],z)
   store.append((v-h).mean(2).flatten(1).cpu().numpy())
  np.savez(f,ix=I,d=np.concatenate(store))
  print('extract',start,len(X),flush=True);del X,A
def read_segment(start,stop):
 mat=[np.load(M/f'fieldmean_{s}.npz')for s in range(start,stop,10)]
 return tuple(np.concatenate([d[k]for d in mat])for k in ['ix','d'])
def lock():
 ix,X=read_segment(0,70)
 mu,u,b,score=twostate(X.astype(float),ix)
 assert score>0
 # The less prevalent state at the beginning of a demonstration is the tentative working state.
 if (((X[ix[:,1]==0]-mu)@u)>b).mean()>.5:u=-u;b=-b
 np.savez(M/'Cstate.npz',mu=mu,q=u,offset=b,separation=score)
 print('locked',score)
def audit():
 import pyarrow.parquet as pq
 p=pq.read_table('lab/real/robot.parquet',columns=['observation.state','episode_index','frame_index','action'])
 ep=p['episode_index'].to_numpy();a=np.stack(p['action'].to_numpy())
 state=np.stack(p['observation.state'].to_numpy())
 base=np.flatnonzero(p['frame_index'].to_numpy()==0)
 ix,X=read_segment(80,100);z=np.load(M/'Cstate.npz')
 score=(X-z['mu'])@z['q']-z['offset']
 # For a window j the last observed pair in X is (8+4j,9+4j).
 # The action-conditioned response predicts t+4. Score state only then.
 idx=base[ix[:,0]]+13+4*ix[:,1]
 assert np.array_equal(ep[idx],ix[:,0])
 rows=[]
 for i in np.unique(ix[:,0]):
  m=ix[:,0]==i;target=state[idx[m],6]>.5
  rows.append(dict(episode=i,positives=int(target.sum()),n=int(m.sum()),auc=auc(score[m],target)))
 active=state[idx,6]>.5
 res=dict(rows=rows,n=len(idx),pooled=auc(score,active),per_episode=np.mean([r['auc']for r in rows if r['auc']!=None]),balanced=.5*((score[active]>0).mean()+(score[~active]<=0).mean()),cmd=auc(score,a[idx-1,6]<.5))
 dump(R/'real_read.json',res)
 print({k:v for k,v in res.items()if k!='rows'})
if __name__=='__main__':extract();lock();audit()

