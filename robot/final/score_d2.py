"""Scoring script, separate from discovery and inference."""
from paired import *
import csv,sys
def audit():
 for f in ['d2_blind','d2_method','d2_prediction']:
  for k,v in read(P/f'lock_{f}.json').items():assert sha(Path(k))==v,k
 assert sha(P/'lock_d2_blind.json')=='7556a4d4a8d19cdb96e82dfbea337a977f5ad7655eeee821a2291bf064f7f33f'
def summarize(d,y,valid,prefix):
 score={};intervention={}
 for name,q in d['scores'].items():
  x=np.array(q)
  a=cls(y[valid],x[valid],interval=True)
  if 'pre'in d:
   pre=np.array(d['pre'][name])
   a.update(before_positive=int(sum(pre>0)),mid_positive=int(sum(x>0)))
   if (~valid).any():
    a['unknown_positive']=int(sum(x[~valid]>0))
    a['low_acc']=(a['correct'])/len(y);a['high_acc']=(a['correct']+int(sum(~valid)))/len(y)
  score[name]=a
  if name in d['tests']:
   test=d['tests'][name];rec={}
   for kind in ['swap','remote','same','rotate']:
    z=np.asarray(test[kind])
    c=cls(y[valid],z[valid]);flip=((x>0)!=(z>0))
    c.update(change_all=int(flip.sum()),flip=int(flip[valid].sum()),n_all=len(z),
       abs_change=float(abs(z-x).mean()),paired=paired((x[valid]>0)==y[valid],(z[valid]>0)==y[valid]))
    if 'before_error'in test:
     err=np.array(test[kind+'_error'])-np.array(test['before_error'])
     c.update(forecast_gain_negative=float(err.mean()),forecast_interval=ci(err))
    rec[kind]=c
   intervention[name]=rec
 if prefix:print(prefix,'n/y',int(valid.sum()),int(y[valid].sum()),', '.join(k+':%.3f/%.3f'%(t['auc']or 0.,t['ba']or 0.)for k,t in score.items()))
 return dict(cls=score,causal=intervention)
def run():
 audit()
 labels=list(csv.DictReader((P/'blind_review.tsv').open(encoding='utf-8-sig'),delimiter='\t'))
 z=read(P/'independent.json')
 assert [int(r['num'])for r in labels]==list(range(200))and len(set(r['ep']for r in z))==len(z)==len(labels)
 y=np.array([i['held']=='1'for i in labels]);valid=np.array([i['held']!='?'for i in labels])
 out=dict(n=len(z),known=int(valid.sum()),delim=int((~valid).sum()),held=int(y.sum()),empty=int((~y&valid).sum()))
 for view in ['cam','hand']:
  d=read(R/f'prospective_{view}.json')
  out[view]=summarize(d,y,valid,view)
  for r,i in zip(labels,z):
   j=i['num'];r.update(episode=i['ep'],frame=i['t'],base=i['pre'],start=i['start'],end=i['end'])
   r.update({view+'_'+k:q[j]for k,q in d['scores'].items()})
   for k,t in d['tests'].items():
    for tag in ['swap','remote']:r[view+'_'+k+'_'+tag]=t[tag][j]
 # scoring-only sensor baselines. Never fed to C, never used to select evaluation rows.
 import sys
 sys.path.insert(0,'lab/isolated')
 import pyarrow.parquet as pq
 q=pq.ParquetFile(D/'droid2/robot0.parquet').read(columns=['observation.state.gripper_position','action.gripper_position','action.gripper_velocity'],use_threads=False)
 ix=[u['offset']+u['t']for u in z];v,g,dv=[q[i].to_numpy()[ix]for i in range(3)]
 out['baselines']={k:cls(y[valid],h[valid],interval=True)for k,h in dict(always=np.ones(len(y)),cmd=g-.5,state=.945-v,impedance=g-v-.04,velocity=dv-.2).items()}
 print('sensors',[(k,round(v['auc'],3),round(v['ba'],3))for k,v in out['baselines'].items()])
 for j,r in enumerate(labels):r.update(measured=float(v[j]),desired=float(g[j]))
 with (R/'independent_scores.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(labels[0]));w.writeheader();w.writerows(labels)
 save(R/'d2_summary.json',out)
def transfer():
 out={}
 for t in ['cup','pan']:
  for group in ['verify','stop'if t=='cup'else 'new']:
   d=read(R/f'transfer_C_{t}_{group}.json')
   y=np.array([read(R/f'protected/{group}/{i}.json')['held']for i in d['ids']])
   out[t+'_'+group]=summarize(d,y,np.ones_like(y),t+'_'+group)
 # The second decision always uses the calibrated K3 gate. First decision uses C.
 d=read(R/'transfer_C_call.json');u={r['id']:r for r in read(R/'loop_pairs.json')}
 assert len(u)==len(d['ids'])
 records=[u[i]for i in d['ids']]
 Y=np.array([r['first_held']for r in records])
 out['loop']=summarize(d,Y,np.ones_like(Y),'calls')
 def outcome(x):
  ans=np.array([r['path']['never'if a>0 else 'always']['success']for r,a in zip(records,x)])
  b=np.array([r['path']['main']['success']for r in records])
  return dict(success=int(ans.sum()),retry=int((np.array(x)<=0).sum()),contrast=paired(b,ans,[r['episode']for r in records]))
 tasks={k:outcome(v)for k,v in d['scores'].items()}
 for tag,tst in d['tests'].items():
  for key in ['swap','remote','same','rotate']:tasks[tag+'_'+key]=outcome(tst[key])
 print('calls',[(k,t['success'])for k,t in tasks.items()])
 out['replay']=tasks
 save(R/'c_transfer.json',out)
if __name__=='__main__':run();transfer()

