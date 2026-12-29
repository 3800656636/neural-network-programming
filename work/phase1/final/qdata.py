"""One final untouched set of trajectories, all from the pinned files already present.
Selection is based on command duration and available history only. Position does not select cases.
"""
from u_data import *
Q=D/'heldout';Q.mkdir(exist_ok=True)
def sources():
 for w in ('hand','side'):
  for f in ([0,1,2]if w=='hand'else [0,1,4]):
   src=U if f>=2 else base
   yield w,f,src/(w+str(f)+'.mp4')
def plan():
 saved=read(P/'u_split.json')
 w=read(P/'wrist.json')
 bad=set(read(P/'independent_meta.json')['overlap']+w['skipped']+saved['removed'])
 avoid={r['ep']for r in saved['blind']+read(P/'independent.json')+w['blind']+w['episodes']}
 raw,(e,i,inds,_,__,a)=metadata_u()
 _,(e0,i0,_,__,___,a0)=metadata()
 found=[];stats={}
 for j in [*range(607),*range(1214,1541)]:
  if j in bad:continue
  r=raw[j];n=r['length']
  assert r['episode_index']==j
  if j<607:E,I,A,offset=e0,i0,a0,r['dataset_from_index']
  else:E,I,A,offset=e,i,a,r['dataset_from_index']-int(inds[0])
  sl=slice(offset,offset+n)
  assert (E[sl]==j).all()and (I[sl]==np.arange(n)).all()
  if n<17:continue
  cand=times(E[sl],I[sl],I[sl],(1-A[sl])[:,None],[j])
  good=[t for t in cand if t['start']>0 and t['t']-t['start']>=8 and t['t']+4<n]
  if not good:continue
  h=max(good,key=lambda x:x['end']-x['start'])
  name='d2'if j<327 else 'w'if j<607 else 'u'
  if j in avoid:continue
  stats[name]=stats.get(name,0)+1
  d=dict(ep=j,n=n,event=h,offset=offset,partition=name)
  for key,cam in [('hand','wrist'),('side','exterior_2')]:
   pre='videos/observation.images.'+cam+'_left/'
   assert r[pre+'chunk_index']==0
   fr=r[pre+'from_timestamp']*15
   assert abs(fr-round(fr))<.01 and abs(r[pre+'to_timestamp']*15-fr-n)<.01
   d[key]=[r[pre+'file_index'],round(fr)]
  found.append(d)
 assert len(found)>=200 and len({f['ep']for f in found})==len(found)
 chosen=[dict(num=i,**found[k])for i,k in enumerate(np.random.default_rng(505381).permutation(len(found))[:200])]
 assert not {s['ep']for s in chosen}.intersection(avoid|bad)
 info=dict(eligible=stats,total=len(found),seed=505381,blind=chosen)
 path=P/'qdata.json'
 if path.exists():assert read(path)==info
 else:save(path,info)
 print('unseen',stats,'selected',len(chosen),sha(path),flush=True)
def extract(view):
 folder=Q/view;folder.mkdir(exist_ok=True)
 tasks=read(P/'qdata.json')['blind']
 for name,num,path in sources():
  if name!=view:continue
  assert sha(path)==read(path.with_suffix('.json'))['lfs']['oid']
  ix={};count=todo=0;buf={}
  for row in tasks:
   f,first=row[name]
   if f!=num:continue
   id=row['num'];ep=row['event'];n=ep['n'];t=ep['t'];p=ep['pre']
   points=[p,max(ep['start']+2,t-7),t,min(n-1,t+7),min(n-1,ep['end']+7)]if name=='side'else [u+a for u in [p,t]for a in [-9,-8,-5,-4,-1,0]]+[t+3,t+4]
   assert min(points)>=0 and max(points)<n
   for b,u in enumerate(points):ix.setdefault(first+u,[]).append((id,b))
   todo+=1
  if not todo:continue
  cap=av.open(str(path));st=cap.streams.video[0];st.thread_count=1
  cap.seek(int((max(0,min(ix)-120)/15)/st.time_base),stream=st,backward=True)
  last=max(ix)
  for im in cap.decode(video=0):
   a=im.pts*15*st.time_base;j=round(a)
   if j>last:break
   if j not in ix:continue
   assert abs(a-j)<.01
   pix=im.to_ndarray(format='rgb24')
   for id,b in ix[j]:
    buf.setdefault(id,{})[b]=pix
    if len(buf[id])==len(points):
     frame=np.stack([buf[id][l]for l in range(len(points))]);del buf[id]
     np.savez_compressed(folder/(str(id)+'.npz'),rgb=frame);count+=1
  cap.close();assert not buf and count==todo
  print(view,num,count,flush=True)
 assert len(list(folder.glob('*.npz')))==200
 if view=='side':
  from PIL import Image
  for i in range(0,200,5):
   def line(j):
    with np.load(folder/f'{j}.npz')as a:return np.concatenate(a['rgb'],axis=1)
   img=Image.fromarray(np.concatenate([line(j)for j in range(i,i+5)],axis=0))
   img.save(Q/f'check_{i//5:02d}.jpg',quality=96)
  seal('q_images',list(Q.glob('check_*.jpg')))
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='plan':plan()
  else:extract(arg)
