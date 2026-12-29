"""Post-hoc audits. Unit of resampling is the episode. No model selection based on these estimates."""
import numpy as np,json,csv
from pathlib import Path
from scipy.stats import rankdata,binomtest
L=Path('lab');M=L/'memory';R=L/'record';S=L/'trials'
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def dump(f,x):
 Path(f).write_text(json.dumps(x,ensure_ascii=False,indent=1,default=lambda o:o.tolist()if isinstance(o,np.ndarray)else o.item()),encoding='utf8')
def savecsv(f,rows):
 with Path(f).open('w',encoding='utf-8-sig',newline='')as g:
  d=csv.DictWriter(g,fieldnames=rows[0].keys());d.writeheader();d.writerows(rows)
def conf(d):
 d=np.array(d,dtype='d')
 n=len(d);sim=np.random.default_rng(71654).choice(d,size=(20000,n),replace=True).mean(1)
 l,r=np.quantile(sim,[.025,.975]);p=int((d>1.e-10).sum());m=int((d< -1.e-10).sum())
 return dict(n=n,mean=d.mean(),lo=l,hi=r,improved=p,worse=m,tie=n-p-m,p=binomtest(p,p+m).pvalue if p+m else 1.)
def auc(score,label):
 m=int(label.sum());n=len(label)-m
 if m*n==0:return None
 return float((rankdata(score)[label].sum()-m*(m+1)/2)/(n*m))
def field_check():
 import pyarrow.parquet as pq
 p=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index','action'])
 ep=p['episode_index'].to_numpy();a=np.stack(p['action'].to_numpy())
 state=np.stack(p['observation.state'].to_numpy())
 base=np.flatnonzero(p['frame_index'].to_numpy()==0)
 pairs=[np.load(M/f'fieldmean_{s}.npz')for s in (80,90)]
 ix,X=[np.concatenate([p[k]for p in pairs])for k in ('ix','d')]
 z=np.load(M/'Cstate.npz');score=(X-z['mu'])@z['q']-z['offset']
 idx=base[ix[:,0]]+13+4*ix[:,1];assert np.array_equal(ep[idx],ix[:,0])
 active=state[idx,6]>.5
 columns=dict(latent=score,actuator=.5-a[idx-1,6],previous=state[idx-4,6]-.5,average_cmd=.5-a[idx[:,None]+np.arange(-4,0),6].mean(1))
 agg={};data=[]
 for i in np.unique(ix[:,0]):
  rows=ix[:,0]==i;y=active[rows]
  data.append(dict(episode=i,n=int(rows.sum()),n_active=y.sum(),**{k:auc(x[rows],y)for k,x in columns.items()}))
 for k,x in columns.items():
  agg[k]=dict(pooled=auc(x,active),by_episode=conf([e[k]for e in data if e[k]!=None]),balanced=.5*((x[active]>0).mean()+(x[~active]<=0).mean()))
 scores=read(R/'C_audit.json')
 d=dict(zip(scores['columns'],np.array(scores['data']).T))
 means={k:float(u.mean())for k,u in d.items()}
 deltas={k:conf(u-d['normal'])for k,u in d.items() if k!='normal'}
 for j,a in enumerate(data):
  for k,v in d.items():a['mse_'+k]=v[j]
 savecsv(R/'real_episodes.csv',data)
 assert abs(agg['latent']['by_episode']['mean']-read(R/'real_read.json')['per_episode'])<1.e-6
 return dict(auc=agg,mse=means,deltas=deltas,windows=len(ix))
def condition(key):
 f=np.load(R/f'program_{key}.npz')
 cols=list(f['cols']);A=f['arr'];ep=A[:,0];assert np.isfinite(A).all()
 assert np.array_equal(A[:,cols.index('off')],A[:,cols.index('removed')])
 arms=['off','sign','gain','sense_edit','reverse_rule']
 C=[cols.index(k)for k in arms]
 # Prequential prediction. Only the measurement from previous window, available at current time, updates a policy.
 # Independent restarts. At t=0 the rule does nothing, tie breaks in favour of off.
 totals=[];decisions=[];steps=[]
 for e in np.unique(ep):
  V=A[ep==e];assert np.array_equal(V[:,1],np.arange(1,len(V)+1))
  cum=np.zeros(len(arms));cost=[]
  for v in V:
   j=int(cum.argmin());obs=v[C]
   cost.append(obs[j]);decisions.append(j)
   steps.append(dict(model=key,episode=int(e),window=int(v[1]),choice=arms[j],measured=float(obs[j]),off=float(obs[0])))
   cum+=obs-obs[0]
  totals.append(dict(zip(cols,V.mean(0)))|dict(online=float(np.mean(cost)),last=arms[int(cum.argmin())],n=len(V)))
  totals[-1]['episode']=int(e)
 savecsv(R/f'interventions_{key}.csv',totals)
 savecsv(R/f'causal_log_{key}.csv',steps)
 avg={k:np.array([v[k]for v in totals])for k in cols[4:]+['online']}
 mean={k:u.mean()for k,u in avg.items()}
 gain={k:conf(avg['off']-u)for k,u in avg.items() if k not in ['off','removed'] and not k.startswith('dist_')}
 return dict(n=len(A),episodes=len(totals),means=mean,gain=gain,last={k:sum(t['last']==k for t in totals)for k in arms},used=dict(zip(arms,np.bincount(decisions,minlength=len(arms)))))
if __name__=='__main__':
 obs=field_check();print('Read',[(k,round(v['by_episode']['mean'],4),round(v['balanced'],4)) for k,v in obs['auc'].items()])
 out={k:condition(k)for k in 'ABC'}
 for k,r in out.items():
  for c in ('sense_edit','online'):
   print(k,c,[round(r['gain'][c][j],7)for j in ['mean','lo','hi','improved','worse']])
  print(k,r['last'])
 dump(R/'offline_summary.json',dict(real=obs,edits=out))
