"""Locked follow-up. Never use same episode for two sides of an alignment. No downstream model fitting."""
import numpy as np,sys
from pathlib import Path
L=Path('lab');M=L/'memory';R=L/'record'
def extra():
 from blind_axes import real_model,readout,tensors,torch,digest
 P=np.load(R/'axis_key.npy')
 m=real_model();h=digest(m)
 z=np.load(M/'Cstate.npz');z=(tensors(z['mu']),tensors(z['q']),float(z['offset']))
 out=[]
 with torch.inference_mode():
  for i in list(range(35))+list(range(80,100)):
   with np.load(L/f'real/ep{i}.npz')as f:
    X=tensors(f['x']);a=tensors(f['a'])
   if len(X)<4:continue
   for start in range(0,len(X)-3,12):
    ids=torch.arange(start,min(start+12,len(X)-3),device=X.device)[:,None]+torch.arange(3,device=X.device)
    v,s=readout(m,X[ids],a[ids],z)
    out.append(np.c_[np.full(len(ids),i),ids[:,0].cpu().numpy(),v.cpu().numpy()@P,s.cpu().numpy()])
   print('extract',i,flush=True)
 assert h==digest(m)
 np.save(M/'anonymous_extra.npy',np.vstack(out))
def validate():
 from match_axes import moments,mean,decide,read,dump,lexicon,savecsv
 import pyarrow.parquet as pq
 tab=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index','action'])
 ids=tab['episode_index'].to_numpy();pose=np.stack(tab['observation.state'].to_numpy());u=np.stack(tab['action'].to_numpy())
 orig=np.load(M/'anonymous_motion.npy')
 rest=np.load(M/'anonymous_extra.npy')
 n=np.vstack([rest[rest[:,0]<35],orig,rest[rest[:,0]>=80]])
 P=np.load(R/'axis_key.npy')
 starts=np.flatnonzero(tab['frame_index'].to_numpy()==0)
 ix=starts[n[:,0].astype(int)]+9+4*n[:,1].astype(int)
 ref=np.c_[n[:,:2],pose[ix+4,:3]-pose[ix,:3],pose[ix+4,6]-.5]
 np.testing.assert_allclose(ref[ref[:,0]<35],lexicon())
 cmd=np.c_[n[:,:2],u[ix[:,None]+np.arange(4),:3].mean(1)@P,n[:,-1]]
 val=n[:,0]>=80
 x=np.load(R/'vision_only.npz')
 np.testing.assert_array_equal(n[val,:2],x['rows'][:,:2])
 # Motion estimates from camera ONLY, still keeping the separately supplied command-conditioned gripper anchor.
 cam=np.c_[n[val,:2],x['rows'][:,9:12]@P,n[val,-1]]
 ref0=moments(ref[~val]);native=moments(n[~val]);cmd0=moments(cmd[~val])
 assert len(ref0)==len(native)==len(cmd0)==70
 def acc(q,v):
  d,H,s,c=decide(q,v)
  return dict(exact=int(np.array_equal(P@H,np.eye(3))),terms=int(np.sum(np.diag(P@H)==1)*2),lift=int((P@d)[2]==1),mapping=(P@H).astype(int),distance=float(min(c)))
 def out_short(x):return [x['exact'],x['terms'],x['lift']]
 def summary(y):
  m=np.mean(y,0)
  return dict(n=len(y),exact=m[0],terms=m[1],lift=m[2])
 rng=np.random.default_rng(82472)
 rows=[]
 for it in range(2000):
  p=rng.permutation(70);a=p[:35];b=p[35:]
  assert not set(a)&set(b)
  g=mean(ref0[a])
  r=acc(g,mean(native[b]));w=acc(g,mean(cmd0[b]))
  rows.append(dict(assignment=it,exact=r['exact'],terms=r['terms'],lift=r['lift'],raw_exact=w['exact'],raw_terms=w['terms'],raw_lift=w['lift']))
 savecsv(R/'axis_partitions.csv',rows)
 stats={k:float(np.mean([r[k]for r in rows]))for k in list(rows[0])[1:]}
 print('partitions',stats,flush=True)
 q=mean(ref0);main=acc(q,mean(moments(n[val])));raw=acc(q,mean(moments(cmd[val])));video=acc(q,mean(moments(cam)))
 print('new split',main,raw,video,flush=True)
 # Circular shifts within an episode destroy its timing relative to the switch, not its motion statistics.
 y=n[val].copy();indices=[np.flatnonzero(y[:,0]==i)for i in range(80,100)]
 null=[]
 for it in range(500):
  shuffled=y.copy()
  for s in indices:
   k=rng.integers(4,len(s)-3)
   shuffled[s,2:5]=np.roll(y[s,2:5],k,axis=0)
  z=acc(q,mean(moments(shuffled)))
  null.append(out_short(z))
 res=dict(partitions=stats,reserved=main,raw=raw,video=video,shift=summary(null))
 dump(R/'axis_stress.json',res);print('null',res['shift'],flush=True)
if __name__=='__main__':
 if 'read'not in sys.argv:extra()
 validate()
