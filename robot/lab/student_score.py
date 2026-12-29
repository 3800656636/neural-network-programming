from offline_stats import *
import pyarrow.parquet as pq,itertools
def run():
 f=np.load(R/'vision_wrist.npz')
 ref=dict(zip(f['cols'],f['rows'].T));z=np.load(R/'student_pred.npy');t=np.load(R/'transfer_pred.npy')
 np.testing.assert_array_equal(z[:,:2],f['rows'][:,:2]);np.testing.assert_array_equal(z[:,:2],t[:,:2])
 tab=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index'])
 b=np.flatnonzero(tab['frame_index'].to_numpy()==0)
 ep=z[:,0].astype(int);idx=b[ep]+ref['t'].astype(int)
 pos=np.stack(tab['observation.state'].to_numpy())[:,:3]
 v=pos[idx+4]-pos[idx];active=abs(v)>.01;truth=v>0
 signed={'student':z[:,2:5],'wrong':z[:,20:23],'online_teacher':t[:,2:5],'prior':f['rows'][:,9:12]}
 joint={'student':z[:,8:20],'wrong':z[:,26:38],'prior':f['rows'][:,21:33]}
 obs={k:[]for k in joint};iep=[];truth_joint=[]
 for h,(j,k)in enumerate(itertools.combinations(range(3),2)):
  sel=active[:,j]&active[:,k];y=2*truth[sel,j]+truth[sel,k]
  iep.extend(ep[sel]);truth_joint.extend(y)
  for name,m in joint.items():obs[name].extend(m[sel,h*4:h*4+4].argmin(1))
 iep=np.array(iep);truth_joint=np.array(truth_joint)
 rows=[]
 for i in range(80,100):
  q=(ep==i)[:,None]&active;ii=iep==i
  one={k:float(((e[q]>0)==truth[q]).mean())for k,e in signed.items()}
  two={'two_'+k:float((np.array(xx)[ii]==truth_joint[ii]).mean())if ii.any()else None for k,xx in obs.items()}
  rows.append(dict(episode=i,n=int(q.sum()),n_joint=int(ii.sum()),**one,**two))
 savecsv(R/'student_episodes.csv',rows)
 vals={k:np.array([r[k]for r in rows if r[k]!=None])for k in list(rows[0])[3:]}
 out={k:conf(v)for k,v in vals.items()}
 for key,v in [('vs_wrong','wrong'),('vs_teacher','online_teacher'),('vs_original','prior'),('two_vs_wrong','two_wrong'),('two_vs_original','two_prior')]:
  out[key]=conf(vals['two_student'if key.startswith('two_')else 'student']-vals[v])
 pooled={k:float((np.array(xx)==truth_joint).mean())for k,xx in obs.items()}
 print('per episode',[(k,round(float(v['mean']),4))for k,v in out.items()]);print('joint',len(iep),pooled)
 dump(R/'student.json',dict(summary=out,pairs=pooled,n_joint=len(iep)))
if __name__=='__main__':run()
