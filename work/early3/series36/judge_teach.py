import numpy as np
from relate import agg,dump,seeds
def run():
 rows=[];undo=[]
 for s in seeds:
  f=np.load(f'raw/teach_{s}.npz');table=f['rules'];index=f['index']
  v=np.load(f'data/vault_{s}.npz')
  names=np.load(f'data/judge_stories_{s}.npz')['vocabulary'];label=np.argsort(names);motion=v['movement'][label]@v['axes']
  assert np.array_equal(names[label],f['names'])
  ids=np.argsort(label)[v['test'][index]];n=len(table);ar=np.arange(n)
  assert (np.sort(ids.reshape(-1,8),axis=1)==np.arange(8)).all()
  assert (table!=np.arange(8)[None]).all()
  assert np.unique(table[::8],axis=0).shape[0]==256
  wanted=[ids]
  for i in range(128):wanted.append(table[ar,wanted[-1]])
  wanted=np.stack(wanted)
  for tag in f.files:
   if not tag.endswith('_trajectory'):continue
   mode=tag[:-11]
   z=f[tag].astype(float);N=len(z)-1;goal=motion[wanted[1:N+1]]
   correct=np.cumsum(goal,axis=0);delta=z[1:]-z[:-1]
   e=np.linalg.norm(delta-goal,axis=-1)
   drift=np.linalg.norm(z[1:]-z[0]-correct,axis=-1)
   pred=(delta@motion.T-np.square(motion).sum(1)/2).argmax(-1)
   nameok=pred==wanted[1:N+1]
   query=f[mode+'_address']==wanted[:N]
   for j in [1,4,16,32,64,128]:
    if j>N:continue
    worst=e[:j].max(0);d=drift[j-1]
    rows.append(dict(seed=s,method=mode,length=j,examples=n,programs=n//8,full=(worst<=.1).mean(),allStarts=(worst<=.1).reshape(-1,8).all(1).mean(),strict=(worst<=.05).mean(),relaxed=(worst<=.20).mean(),meaning=nameok[:j].all(0).mean(),read=query[:j].all(0).mean(),meanDrift=d.mean(),p95Drift=np.quantile(d,.95),within=(d<=.10).mean(),maxSingle=e[:j].max()))
  f1=np.load(f'raw/undo_{s}.npz');new=f1['edited'];orig=f1['base'];back=f1['recalled']
  changed=ids<2;command=np.where(changed,1-ids,ids)
  z=f['read_trajectory'][0];err=np.linalg.norm(new-z-motion[command],axis=-1)
  undo.append(dict(seed=s,n=n,aimed=changed.sum(),targetCorrect=(err[changed]<=.1).mean(),protected=(orig[~changed]==new[~changed]).all(1).mean(),rollback=(orig==back).all(1).mean()))
 dump('summary/C_teach_seed.csv',rows);dump('summary/C_undo.csv',undo)
 out=agg(rows,['method','length'],list(rows[0])[5:])
 dump('summary/C_teach.csv',out)
 for x in out:
  if x['length'] in [16,128]:print(x['method'],x['length'],np.round([x[k]for k in ['full','strict','meaning','allStarts','meanDrift','within']],4))
if __name__=='__main__':run()
