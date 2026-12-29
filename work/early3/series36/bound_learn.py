from thirty_feedback import separate,where
from thirty_closed import closed,covers
from bound_world import observer
from frozen_numpy import *
from stats36 import *
import time
def attempt(G,T,respond,h,budget=300):
 support=covers(30,T)
 seen=np.zeros((30,30),bool);history=[];log=[]
 def ask(a,b):
  counts=np.zeros(30,int)
  for _ in range(budget-len(history)):
   y=respond(a,b)
   counts[y]+=1
   history.append((a,b,y))
   if counts[y]-np.partition(counts,-2)[-2]>=h:
    seen[a,b]=True;log.append((a,b,y));return True
  return False
 def end(k,addr=np.full(30,-1)):
  return len(history),len(log),k,addr,history
 for i in range(30):
  if not ask(i,i):return end(-2)
 while True:
  c,w=closed(30,log,G,T,support)
  if c==1:return end(1,w[0])
  if c!=2:return end(c)
  pick=separate(G,T,*w,seen)
  if pick is None:return end(c)
  if not ask(*pick):return end(-2)
def run(s):
 dest=Path(f'raw/bound30_{s}.npz')
 if dest.is_file():return
 t0=time.time()
 d=dense(f'models/letters_{s}.npz');code=dense(f'models/terms_{s}.npz')
 delta=execute(code['write'],d)
 cam=dense(where/f'boundInput_{s}.npz')['frames']
 P=sensor(cam.reshape(-1,2,12),d).reshape(-1,72)
 ids=(unit(P)@code['key'].T).argmax(1).reshape(64,2,30)
 assert (np.sort(ids,axis=2)==np.arange(30)).all()
 lang=dense(where/f'boundText_{s}.npz');G,T=lang['guard'],lang['rule']
 records=[]
 for j in range(64):
  a0,b0=ids[j].argsort(1)
  for event in ('none','ten','quarter','concentrated'):
   for h in ([4]if event in ('none','ten')else [2,3,4]):
    read=observer(s,j,event)
    def feedback(a,b):
     loc,other=a0[a],b0[b]
     actual=read(loc,other)
     y=delta+cam[j,0,loc,1]
     return int(np.square(actual-y).sum(1).argmin())
    g,n,k,addr,obs=attempt(G[j],T[j],feedback,h)
    trace=np.full((300,3),-1,dtype='i2');trace[:g]=obs
    records.append((j,event,h,g,n,k,addr,trace))
 names=['panel','event','h','cost','distinct','accepted','code','trace']
 np.savez_compressed(dest,inputID=ids,**dict(zip(names,map(np.stack,zip(*records)))))
 print(s,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
 for s in range(6201,6209):run(s)
