from relate import *
def judge():
 H=[];rows=[]
 for s in seeds:
  z=np.load(f'raw/caldrift_{s}.npz')
  v=np.load(f'data/vault_{s}.npz')
  words=np.load(f'data/judge_stories_{s}.npz')['vocabulary']
  motion=v['movement']@v['axes']
  # Evaluate six text combinations omitted from all matching, one meaning at a time.
  h=np.load(f'raw/hybrid_{s}.npz')
  y=np.load(f'raw/hybridwrite_{s}.npz')['pred']
  target=np.array([[motion[list(words).index(a+'向'+d)]for a in ['慢','快']]for d in h['dirs']])
  err=np.linalg.norm(y-target[None,None,:,:,None],axis=-1)
  for i,source in enumerate(h['source']):
   for j,method in enumerate(h['names']):
    e=err[i,j,np.arange(4)!=source]
    H.append(dict(seed=s,world=i//4%16,donor=source,condition='shared'if i<64 else 'independent',n=[128,512,2048,8192][i%4],method=method,correct=np.mean(e<=.1),allSix=np.max(e)<=.1,strict=np.mean(e<=.05),mae=e.mean()))
  key=np.argsort(words);move=motion[key]
  assert np.array_equal(z['names'],words[key])
  first=np.argsort(key)[np.load(f'data/answer_{s}.npy')[z['index']]]
  assert np.all(np.sort(first.reshape(-1,8),axis=1)==np.arange(8))
  inst=z['program']
  assert np.unique(inst[::8],axis=0).shape[0]==256
  assert len(set(map(tuple,inst[::8]))&set(map(tuple,np.load(f'raw/teach_{s}.npz')['rules'][::8])))<256
  cur=first;timeline=[]
  for i in range(128):
   cur=inst[np.arange(len(inst)),cur];timeline.append(cur)
  velocity=move[np.array(timeline)]
  desired=velocity.cumsum(0)
  for method in ['old','feedback','discover','train','anti','raw']:
   tr=z[method+'_tr'].astype(float)
   step=np.linalg.norm(np.diff(tr,axis=0)-velocity,axis=2)
   drift=np.linalg.norm(tr[1:]-tr[0]-desired,axis=2)
   for n in [1,16,32,64,128]:
    rows.append(dict(seed=s,method=method,L=n,programs=256,samples=len(inst),localStrict=(np.max(step[:n],axis=0)<=.05).mean(),meanFinal=drift[n-1].mean(),maxFinal=drift[n-1].max(),p95=np.quantile(drift[n-1],.95),within10=(drift[n-1]<=.10).mean(),within05=(drift[n-1]<=.05).mean(),whole10=(drift[:n].max(0)<=.10).mean(),allStart10=(drift[n-1].reshape(-1,8).max(1)<=.10).mean()))
 dump('summary/C3_write_case.csv',H)
 dump('summary/C3_write.csv',agg(H,['method','condition','n'],['correct','allSix','strict','mae']))
 dump('summary/C_drift_seed.csv',rows)
 out=agg(rows,['method','L'],list(rows[0])[3:])
 dump('summary/C_drift.csv',out)
 for v in out:
  if v['L']==128:print(v['method'],np.round([v[k] for k in ('meanFinal','within10','whole10','allStart10')],5))
if __name__=='__main__':judge()

