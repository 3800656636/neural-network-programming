"""Select by commanded event timing. This is NOT contact ground truth.
Later scores use independent, blind camera review. The classifier never sees these times.
"""
from real_index import *
def clamp4(n,x):
 return int(min(1+4*((n-2)//4),max(9,1+4*round((x-1)/4))))
def times(E,I,S,A,episodes):
 rows=[]
 for i in episodes:
  s=S[E==i];a=A[E==i];n=len(a)
  bts=bouts(a[:,-1]<.5);fused=[]
  for b,e in bts:
   if fused and b<=fused[-1][1]+5:fused[-1][1]=e
   else:fused.append([b,e])
  valid=[(b,e)for b,e in fused if e-b>=13 and b>=10]
  for k,(b,e) in enumerate(valid):
   t=clamp4(n,b+.60*(e-b));u=clamp4(n,b-7)
   assert t<e and t>=b and u<=b
   rows.append(dict(id=f'{i}_{k}',ep=i,pre=u,start=b,t=t,end=e,n=n))
  if not valid:
   t=clamp4(n,.6*n);u=clamp4(n,.2*n)
   rows.append(dict(id=f'{i}_idle',ep=i,pre=u,start=0,t=t,end=n,n=n))
 return rows
def getwin(split='test'):
 raw=data()
 ids={'fit':range(70),'test':range(80,100),'dev':range(70,80)}
 return times(*raw,ids[split])
def render(name='side',split='test'):
 dst=D/'review';dst.mkdir(exist_ok=True)
 rows=getwin(split);E,I,_,_=data()
 path=root/{'side':'camera2.mp4','wrist':'wrist.mp4','main':'camera.mp4'}[name]
 table=read(root/'droid_files.json');ref=table['siblings'][{'main':7,'side':8,'wrist':9}[name]]
 assert sha(path)==ref['lfs']['sha256']
 ix={}
 for z in rows:
  loc=int(np.where(E==z['ep'])[0][0])
  t=z['t'];b=z['start'];end=z['end'];n=z['n']
  marks=[z['pre'],min(b+6,t),max(t-6,b+2),t,min(t+7,n-1),min(end+10,n-1)]
  for j,i in enumerate(marks):ix.setdefault(loc+i,[]).append((z['id'],j))
 container=av.open(str(path))
 stream=container.streams.video[0];stream.thread_count=2
 arr={}
 first=min(ix);container.seek(int((max(0,first-20)/15)/stream.time_base),stream=stream,backward=True)
 for frame in container.decode(video=0):
  i=int(round(float(frame.pts*stream.time_base)*15))
  if i>max(ix):break
  if i in ix:
   pix=frame.to_ndarray(format='rgb24')
   for key,j in ix[i]:arr[(key,j)]=pix
 # Unmodified RGB frame contact sheets, strictly for observation review.
 for j in range(0,len(rows),5):
  group=rows[j:j+5];frames=np.concatenate([np.concatenate([arr[r['id'],h]for h in range(6)],axis=1)for r in group],axis=0)
  from PIL import Image
  Image.fromarray(frames).save(dst/f'{split}_{name}_{j//5}.jpg',quality=96)
  print(j//5,[r['id']for r in group],flush=True)
 container.close()
if __name__=='__main__':
 for s in ['fit','dev','test']:
  r=getwin(s);save(P/f'episodes_{s}.json',r);print(s,len(r),flush=True)
 for k in sys.argv[1:]:render(k)
