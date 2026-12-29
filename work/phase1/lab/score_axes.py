"""Scoring only, after the blind assignment has been saved."""
from offline_stats import *
def score():
 import pyarrow.parquet as pq
 f=read(M/'match_axes.json');P=np.load(R/'axis_key.npy')
 K=P@np.array(f['transform']);u=P@np.array(f['lift'])
 a=np.load(R/'vision_only.npz');d=dict(zip(a['cols'],a['rows'].T))
 t=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index','action'])
 state=np.stack(t['observation.state'].to_numpy())[:,:3];act=np.stack(t['action'].to_numpy())[:,:3]
 base=np.flatnonzero(t['frame_index'].to_numpy()==0)
 idx=base[d['episode'].astype(int)]+d['t'].astype(int)
 V=state[idx+4]-state[idx];A=act[idx[:,None]+np.arange(4)].mean(1)
 D=np.stack([d['coef'+str(i)]for i in range(3)],1)
 def audit(x,y):
  good=abs(y)>.01
  return dict(n=good.sum(),accuracy=np.mean((x[good]>0)==(y[good]>0)),auc=auc(x[good],y[good]>0))
 res=dict(lift=u,axis_mapping=K,correct_signed_terms=int(2*np.sum(np.diag(K)==1)),signed_lift_correct=bool(u[2]==1),lift_camera=audit(D@u,V[:,2]),all_camera=audit(D@K,V),port_to_state_corr=np.corrcoef(np.c_[V,A].T)[:3,3:],bootstrap=f['replication'])
 dump(R/'axes_audit.json',res)
 print('result',res,flush=True)
if __name__=='__main__':score()
