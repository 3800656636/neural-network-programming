"""Post-lock physical scorer for adapted wrist camera. No access to this table by the writer."""
from offline_stats import *
import pyarrow.parquet as pq
def run():
 w=np.load(R/'wrist_pred.npy');f=np.load(R/'vision_wrist.npz');d=dict(zip(f['cols'],f['rows'].T))
 np.testing.assert_array_equal(f['rows'][:,:2],w[:,:2])
 tab=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index'])
 start=np.flatnonzero(tab['frame_index'].to_numpy()==0)
 ep=w[:,0].astype(int);idx=start[ep]+d['t'].astype(int)
 np.testing.assert_array_equal(tab['episode_index'].to_numpy()[idx+4],ep)
 p=np.stack(tab['observation.state'].to_numpy())[:,:3]
 v=p[idx+4]-p[idx];active=abs(v)>.01;positive=v>0
 systems={'unchanged':f['rows'][:,9:12],'write':w[:,2:5],'wrong':w[:,5:8],'visual':w[:,8:11],'off_visual':w[:,11:14]}
 rows=[]
 for i in range(80,100):
  a=active&(ep==i)[:,None]
  data={k:float(((s[a]>0)==positive[a]).mean())for k,s in systems.items()}
  rows.append(dict(episode=i,n=int(a.sum()),**data))
 savecsv(R/'wrist_episodes.csv',rows)
 per={k:np.array([a[k]for a in rows])for k in systems}
 stats={k:conf(t)for k,t in per.items()}
 for k in ['unchanged','wrong','visual']:
  stats['write_minus_'+k]=conf(per['write']-per[k])
 out={}
 for k,s in systems.items():
  axes=[]
  for j in range(3):
   ix=active[:,j];x=s[ix,j];y=positive[ix,j]
   axes.append(dict(n=ix.sum(),auc=auc(x,y),acc=((x>0)==y).mean(),balanced=.5*((x[y]>0).mean()+(x[~y]<=0).mean())))
  out[k]=dict(axes=axes,pooled=((s[active]>0)==positive[active]).mean())
 print([(k,round(float(q['mean']),5),round(float(q['lo']),5),round(float(q['hi']),5),int(q['improved'])) for k,q in stats.items()])
 print('auc',[(k,[round(float(u['auc']),3)for u in v['axes']])for k,v in out.items()])
 dump(R/'wrist_result.json',dict(summary=stats,metrics=out))
 assert abs(read(R/'multiview.json')['wrist']['stats']['coef']['mean']-stats['unchanged']['mean'])<1.e-7
if __name__=='__main__':run()
