from offline_stats import *
import pyarrow.parquet as pq
def assess():
 x=np.load(R/'transfer_pred.npy');w=np.load(R/'wrist_pred.npy')
 f=np.load(R/'vision_wrist.npz');d=dict(zip(f['cols'],f['rows'].T))
 np.testing.assert_array_equal(f['rows'][:,:2],x[:,:2])
 np.testing.assert_array_equal(w[:,:2],x[:,:2])
 tab=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index'])
 ep=x[:,0].astype(int);ix=np.flatnonzero(tab['frame_index'].to_numpy()==0)[ep]+d['t'].astype(int)
 xyz=np.stack(tab['observation.state'].to_numpy())[:,:3]
 dv=xyz[ix+4]-xyz[ix];active=abs(dv)>.01;y=dv>0
 systems={'transfer':x[:,2:5],'derivative':x[:,5:8],'wrong':x[:,8:11],'d_wrong':x[:,11:14],'target':w[:,8:11]}
 rows=[]
 for i in range(80,100):
  valid=ep==i;signs=active&valid[:,None]
  v={k:float(((p[signs]>0)==y[signs]).mean())for k,p in systems.items()}
  agreement={k+'_agreement':float(((p[valid]>0)==(systems['target'][valid]>0)).mean())for k,p in systems.items()if k!='target'}
  rows.append(dict(episode=i,count=int(signs.sum()),**v,**agreement,cosine=float(x[valid,14:17].mean()),residual=float(x[valid,17:20].mean())))
 savecsv(R/'transfer_episodes.csv',rows)
 vals={k:np.array([r[k]for r in rows])for k in rows[0].keys()if k not in ('episode','count')}
 result={k:conf(v)for k,v in vals.items()}
 result['vs_wrong']=conf(vals['transfer']-vals['wrong']);result['vs_target']=conf(vals['transfer']-vals['target'])
 print([(k,round(float(r['mean']),4))for k,r in result.items()])
 dump(R/'transfer.json',result)
if __name__=='__main__':assess()
