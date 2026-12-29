from pathlib import Path
import json,csv,numpy as np
from collections import defaultdict
def dump(f,rs):
 with open(f,'w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def describe(tag='primaryG'):
 rows=[];sens=[];logs=[];grp=defaultdict(list);answers={};valcurve=[]
 for f in sorted((Path('raw')/tag).glob('*.json')):
  m=json.loads(f.read_text());d=np.load(f.with_suffix('.npz'))
  t=(m['target'],m['mode'],m['compiler']);grp[t].append(m['seed'])
  r={k:m[k]for k in ('mode','target','compiler','compiler_params','seed','params','stepcount','batch','n','lr','train_sec','eval_sec','peakMB')}
  r.update(val1rmse=m['val'][-1][2],val1ok=m['val'][-1][3])
  r['pTokens']=r['params']*r['stepcount']*r['batch']
  for clock,loss,rmse,ok in m['val']:
   valcurve.append({**r,'at':clock,'batchLoss':loss,'valRMSE':rmse,'valOK':ok})
  for key in ['in','out']:
   e=d[key];side=d['side'+key]
   w=np.maximum.accumulate(e,axis=0);side=np.maximum.accumulate(side,axis=0)
   ar=(w<=.10)
   for j in [1,2,4,8,16,32]:r[key+str(j)]=ar[j-1].mean()
   r[key+'16side']=(side[15]<=.10).mean()
   r[key+'16rmsmax']=np.sqrt(np.square(e[15].astype('float64')).mean())
   r[key+'16strict']=(w[15]<=.05).mean()
   r[key+'16loose']=(w[15]<=.2).mean()
   r[key+'90L']=int(np.sum(ar.mean(1)>=.90))
   r[key+'50L']=int(np.sum(ar.mean(1)>=.50))
   answers[(*t,key,m['seed'])]=ar[[0,3,7,15,31]]
  rows.append(r)
 if not rows:return
 def means(t):
  rr=[q for q in rows if (q['target'],q['mode'],q['compiler'])==t]
  ret=dict(target=t[0],mode=t[1],compiler=t[2],count=len(rr))
  for k in rr[0]:
   if k not in ['target','mode','compiler','seed']:ret[k]=np.mean([q[k]for q in rr])
  for k in ['in16','out16','in32','out32']:
   x=[q[k]for q in rr];ret[k+'Min']=min(x);ret[k+'Max']=max(x)
  return ret
 agg=[means(t) for t in sorted(grp)]
 for pre,rs in [('',agg),('_seed',rows),('_validation',valcurve)]:dump('summary/'+tag+pre+'.csv',rs)
 print(tag,len(rows))
 for a in agg:
  print(a['target'],a['mode'],a['compiler'],a['count'],np.round([a[k]*100 for k in ['in1','in16','out16','in32','out32']],2))
 if tag not in ['primaryG','allocG']:return
 stats=[]
 # Paired across common trajectories. Intervals concern the fixed set of trained models, not the population of training seeds.
 r=np.random.default_rng(760122)
 for t in sorted(grp):
  if len(grp[t])!=3:continue
  if tag=='primaryG':refs=[(t[0],'plain',0),(t[0],'gated',0),(100000000,'plain',0),(100000000,'basis',0)]
  else:refs=[(t[0],'basis',0)]
  for u in set(refs):
   if t==u or u not in grp or sorted(grp[u])!=sorted(grp[t]):continue
   for k in ['in','out']:
    v=np.stack([answers[(*t,k,s)].astype(float)-answers[(*u,k,s)]for s in sorted(grp[t])])
    for j,l in [(3,16),(4,32)]:
     a=v[:,j].mean(0)
     values,counts=np.unique(np.round(a,8),return_counts=True)
     bootstrap=(r.multinomial(len(a),counts/len(a),5000)@values)/len(a)
     lo,hi=np.quantile(bootstrap,[.025,.975])
     stats.append(dict(target=t[0],mode=t[1],compiler=t[2],vsSize=u[0],vsMode=u[1],vsC=u[2],range=k,length=l,gap=a.mean(),lo=lo,hi=hi,seedsWon=int((v[:,j].mean(1)>0).sum())))
 if stats:dump(f'summary/{tag}_delta.csv',stats)
if __name__=='__main__':
 import sys
 for tag in sys.argv[1:] or ['primaryG','allocG']:describe(tag)
