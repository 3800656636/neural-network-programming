"""Summarize a fixed set of cross-model trials. Mean within receiver first; no pseudo-replication."""
from stats36 import *
data=read('summary/H2_repeat.csv')
rows=[];overall=[]
for method,b in sorted(set((r['mode'],int(r['budget']))for r in data)):
 keep=[r for r in data if r['mode']==method and int(r['budget'])==b]
 group=[]
 for a,s in sorted(set((r['model'],r['seed'])for r in keep)):
  ds=[r for r in keep if (r['model'],r['seed'])==(a,s)]
  assert len(ds)==(1 if method=='native'else 24)
  orig=next(float(r['complete'])for r in data if (r['model'],r['seed'])==(a,s)and r['mode']=='native')
  means={k:np.mean([float(r[k])for r in ds])for k in ('complete','gained','lost','selected')}
  gain=means['complete']-orig
  assert abs(gain-(means['gained']-means['lost']))<1.e-8
  rec=dict(method=method,budget=b,model=a,seed=s,repeats=len(ds),native=orig,**means,gain=gain)
  rows.append(rec);group.append(rec)
 gain=np.array([v['gain']for v in group])
 overall.append(dict(method=method,budget=b,receivers=len(group),**{k:np.mean([v[k]for v in group])for k in ('native','complete','gained','lost','selected','gain')},
     better=(gain>1.e-10).sum(),ties=(abs(gain)<=1.e-10).sum(),worse=(gain< -1.e-10).sum(),worst=gain.min(),best=gain.max(),median=np.median(gain)))
write('summary/H2_receivers.csv',rows);write('summary/H2_summary.csv',overall)
for k in overall:
 if k['method']in ['native','screen','excludeSelf']:
  print(k['method'],k['budget'],*(round(k[d],4)for d in ['complete','better','ties','worse','worst','best','median']))
