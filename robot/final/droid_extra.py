"""DROID v1.0.1 selection. No ground truth / success, language, or test features are used to choose frames.
One checkpoint per episode, all in same closing phase. Exact v3 timing verified.
"""
from windows import *
X=D/'droid2'
def get(key):
 q=X/f'{key}0.json';assert q.exists(),q
 d=read(q);path=X/(key+'0'+Path(d['path']).suffix)
 assert path.stat().st_size==d['size']
 return path
def roster():
 e,i,s,a=data()
 # Compare outdoor collection versions on recorded Cartesian trajectories, not dataset index.
 q=pq.ParquetFile(get('meta'))
 cols=[k for k in q.schema_arrow.names if k.startswith(('videos','episode_index','length','dataset_from_index','data/'))]
 v=q.read(columns=cols,use_threads=False).to_pylist()
 entries=[l for l in v if all(y==0 for k,y in l.items()if k.endswith(('file_index','chunk_index')))]
 assert [l['episode_index']for l in entries]==list(range(len(entries)))
 n=sum(r['length']for r in entries)
 a=pq.ParquetFile(get('robot')).read(columns=['observation.state.cartesian_position','episode_index','frame_index','action.gripper_position'],use_threads=False).slice(0,n)
 pos=a[0].combine_chunks().values.to_numpy().reshape(-1,6);E=a[1].to_numpy();I=a[2].to_numpy();G=a[3].to_numpy()
 # DROID v1.0.1 uses 0 for open, 1 for closed in action.gripper_position. Old data action used inverse.
 known=set();skip=[];eligible=[];closed=0;reasons={}
 def duplicate(x):
  # disallow same starting pose at 1e-5 tolerance in first observation or any full ten-frame block
  return np.linalg.norm(x[0]-s[i==0,:6],axis=1).min()<1.e-5 or any(h in known for h in hashes(x))
 def hashes(x):
  return [hashlib.sha256(np.ascontiguousarray(np.round(x[f:f+10],5)).tobytes()).hexdigest()for f in range(0,len(x)-9,10)]
 for old in range(100):known.update(hashes(s[e==old,:6]))
 for r in entries:
  j=r['episode_index'];l=r['length'];f=r['dataset_from_index'];a=slice(f,f+l)
  assert np.all(E[a]==j)and np.array_equal(I[a],np.arange(l))
  assert all(abs(15*y-f)<.05 for k,y in r.items()if k.endswith('from_timestamp'))
  assert all(abs(15*y-f-l)<.05 for k,y in r.items()if k.endswith('to_timestamp'))
  if duplicate(pos[a]):
   skip.append(j);continue
  known.update(hashes(pos[a]))
  events=times(np.full(l,j),I[a],I[a],(1-G[a])[:,None],[j])
  valid=[k for k in events if k['start']>0 and k['t']-k['start']>=8]
  if not valid:continue
  rr=max(valid,key=lambda u:u['end']-u['start'])
  rr['offset']=f
  eligible.append(rr)
 rng=np.random.default_rng(49291)
 choice=rng.permutation(len(eligible))[:200]
 out=[eligible[n]for n in choice]
 for j,r in enumerate(out):r['num']=j
 inventory=dict(total=len(entries),overlap=skip,eligible=len(eligible),n=len(out),data_sha=sha(get('robot')),meta_sha=sha(get('meta')))
 print(inventory,flush=True)
 save(P/'independent_meta.json',inventory);save(P/'independent.json',out)
def prepare(view='side',batch=5):
 seq=read(P/'independent.json')
 path=get(view);digest=sha(path);assert digest==read(X/f'{view}0.json')['lfs']['oid']
 print(view,digest,flush=True)
 ref={}
 h=0
 folder=X/view;folder.mkdir(exist_ok=True)
 # Streams never cross trajectory boundaries, t is the last visible policy frame.
 for r in seq:
  t,b,e,end=[r[k]for k in ('t','start','end','n')]
  if view=='side':sel=[r['pre'],max(b+2,t-7),t,min(t+7,end-1),min(e+7,end-1)]
  else:sel=[min(u,end-1)for w in [r['pre'],t,min(t+4,end-1)]for u in [w-9,w-8,w-5,w-4,w-1,w]]
  for ix,rel in enumerate(sel):
   assert 0<=rel<end
   ref.setdefault(r['offset']+rel,[]).append((r['num'],ix))
  h=len(sel)
 container=av.open(str(path));stream=container.streams.video[0];stream.thread_count=2
 pending={};count=0
 for frame in container.decode(video=0):
  j=round(15*float(frame.pts*stream.time_base))
  if j>max(ref):break
  if j not in ref:continue
  assert abs(15*float(frame.pts*stream.time_base)-j)<.05
  pix=frame.to_ndarray(format='rgb24')
  assert pix.shape==(180,320,3)
  for k,t in ref[j]:
   pending.setdefault(k,{})[t]=pix
   if len(pending[k])==h:
    u=np.stack([pending[k][l]for l in range(h)]);del pending[k]
    np.savez_compressed(folder/f'{k}.npz',rgb=u)
    count+=1
    if count%50==0:print(view,count,flush=True)
 container.close()
 assert not pending and count==len(seq)
 if view=='side':
  from PIL import Image
  for i in range(0,count,batch):
   def row(k):
    with np.load(folder/f'{k}.npz')as g:return np.concatenate(g['rgb'],axis=1)
   rgb=np.concatenate([row(k)for k in range(i,min(count,i+batch))],axis=0)
   img=Image.fromarray(rgb)
   img.save(D/'review'/f'blind_{i//batch:02d}.jpg',quality=97)
 print('sealed',view,count,flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='roster':roster()
  else:prepare(arg)

