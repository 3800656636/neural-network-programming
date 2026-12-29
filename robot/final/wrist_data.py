"""Independent real wrist-camera validation split for an action-conditioned self-supervised model.
This script handles sensory metadata and selection. No held-object labels are loaded.
"""
from windows import *
import hashlib,time
base=D/'droid2'
W=D/'wrist';W.mkdir(exist_ok=True)
def metadata():
 p=pq.ParquetFile(base/'meta0.parquet');raw=p.read(columns=[k for k in p.schema_arrow.names if k.startswith(('episode_index','length','dataset_from_index','videos/'))],use_threads=False).slice(0,1028).to_pylist()
 p=pq.ParquetFile(base/'robot0.parquet');keys=['episode_index','frame_index','observation.state.cartesian_position','observation.state.gripper_position','action.cartesian_velocity','action.gripper_position']
 q=p.read(columns=keys,use_threads=False)
 a=[]
 for name in keys:
  b=q[name].combine_chunks()
  a.append(b.values.to_numpy().reshape(-1,6)if name.endswith(('.cartesian_position','.cartesian_velocity'))else b.to_numpy())
 return raw,a
def define():
 rows,(E,I,S,G,U,A)=metadata()
 old,ix,X,_=data()
 used=set()
 def hashes(z):
  return [hashlib.sha256(np.ascontiguousarray(np.round(z[i:i+10],5)).tobytes()).hexdigest() for i in range(0,len(z)-9,10)]
 for k in range(100):used.update(hashes(X[old==k,:6]))
 def duplicate(z):
  if float(np.linalg.norm(X[ix==0,:6]-z[0],axis=1).min())<1.e-5:return True
  return any(d in used for d in hashes(z))
 keep=[];ignore=[];eligible=[];steps=[]
 for ep,row in enumerate(rows):
  start,n=row['dataset_from_index'],row['length'];i=slice(start,start+n)
  assert row['episode_index']==ep and np.all(E[i]==ep)and np.all(I[i]==np.arange(n))
  z=S[i]
  if ep<327:used.update(hashes(z));continue
  if duplicate(z)or n<17:
   ignore.append(ep);continue
  used.update(hashes(z))
  meta=dict(ep=ep,n=n,offset=start)
  for field,cam in [('hand','wrist'),('side','exterior_2')]:
   path='videos/observation.images.'+cam+'_left/'
   assert not row[path+'chunk_index']
   a=row[path+'from_timestamp']*15;b=row[path+'to_timestamp']*15
   assert abs(a-round(a))<.01 and abs((b-a)-n)<.01
   meta[field]=[row[path+'file_index'],round(a)]
  events=times(np.full(n,ep),I[i],G[i],(1-A[i])[:,None],[ep])
  valid=[k for k in events if k['start']>0 and k['t']-k['start']>=8]
  if ep<607:
   assert meta['side'][0]==1
   if not valid:continue
   h=max(valid,key=lambda x:x['end']-x['start'])
   eligible.append(dict(**meta,event=h))
  else:
   assert meta['hand'][0]==1
   phase='train'if ep<988 else 'valid' if ep<1008 else 'forecast'
   keep.append(dict(**meta,split=phase))
   if phase=='train':steps.extend(r for r in valid if r['end']+10<n)
 choice=np.random.default_rng(85736).permutation(len(eligible))[:200]
 test=[dict(num=j,**eligible[t])for j,t in enumerate(choice)]
 assert len(test)==200 and {h['ep']for h in keep}.isdisjoint({h['ep']for h in test})
 plan=dict(episodes=keep,events=steps,blind=test,skipped=ignore,candidates=len(eligible))
 if (P/'wrist.json').exists():assert read(P/'wrist.json')==plan
 else:save(P/'wrist.json',plan)
 print('training inventory',len(keep),'eligible',len(eligible),'blind',len(test),'exclusions',ignore,'training events',len(steps),flush=True)
def video(view,i):
 path=base/f'{view}{i}.mp4';assert sha(path)==read(base/f'{view}{i}.json')['lfs']['oid']
 return path
def blind(name):
 tasks=read(P/'wrist.json')['blind'];folder=W/name;folder.mkdir(exist_ok=True)
 for num in ([1] if name=='side' else [0,1]):
  ix={};todo=0
  for r in tasks:
   f,start=r[name]
   if num!=f:continue
   h=r['event'];t=h['t'];n=h['n']
   pts=[h['pre'],max(t-7,h['start']+2),t,min(t+7,n-1),min(h['end']+7,n-1)] if name=='side'else [b+d for b in [h['pre'],t]for d in [-9,-8,-5,-4,-1,0]]+[min(t+d,n-1)for d in (3,4)]
   assert min(pts)>=0 and max(pts)<n
   for k,l in enumerate(pts):ix.setdefault(start+l,[]).append((r['num'],k))
   todo+=1
  container=av.open(str(video(name,num)));stream=container.streams.video[0];stream.thread_count=2
  first=min(ix);container.seek(int((max(0,first-120)/15)/stream.time_base),stream=stream,backward=True)
  buf={};count=0
  for frame in container.decode(video=0):
   f=frame.pts*stream.time_base*15;j=round(f)
   if j>max(ix):break
   if j not in ix:continue
   assert abs(f-j)<.01
   rgb=frame.to_ndarray(format='rgb24')
   for ident,k in ix[j]:
    buf.setdefault(ident,{})[k]=rgb
    if len(buf[ident])==len(pts):
     raw=np.stack([buf[ident][c]for c in range(len(pts))])
     np.savez_compressed(folder/f'{ident}.npz',rgb=raw)
     del buf[ident];count+=1
  container.close();print(name,num,count,'/',todo,flush=True)
  assert not buf and count==todo
 if name=='side':
  from PIL import Image
  for i in range(0,200,5):
   def line(j):
    with np.load(folder/f'{j}.npz')as a:return np.concatenate(a['rgb'],axis=1)
   Image.fromarray(np.concatenate([line(j)for j in range(i,i+5)],axis=0)).save(W/f'check_{i//5:02d}.jpg',quality=96)
if __name__=='__main__':
 for s in sys.argv[1:]:
  if s=='define':define()
  else:blind(s)

