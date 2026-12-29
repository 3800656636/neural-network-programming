from bound_learn import *
from bound_bridge import provide
from thirty_closed import search
def checks(trace,h):
 rows=[];cnt=np.zeros((30,30,30),int);seen=set()
 for a,b,c in trace:
  assert (int(a),int(b))not in seen
  cnt[a,b,c]+=1
  x=cnt[a,b]
  if x[c]-np.partition(x,-2)[-2]>=h:
   rows.append((int(a),int(b),int(c)));seen.add((int(a),int(b)))
 return rows
def third(s,j,k,h,db,G,T,cam,delta,ix):
 n,_,found,original,records=db
 if found!=2:return n,found,original,[],[]
 seen=np.zeros((30,30),bool)
 primary=checks(records,h)
 B,R,f=provide(s,j,k)
 u,v=ix[j].argsort(1)
 extra=[];steps=[];prior=search(30,primary,G,T,limit=100)
 while True:
  cur=search(30,primary,G,T,extra=extra)
  if len(cur)<=1:return n+len(steps),len(cur),cur[0]if cur else np.full(30,-1),steps,prior
  sel=separate(B,R,*cur,seen)
  if sel is None:return n+len(steps),2,np.full(30,-1),steps,prior
  a,b=sel
  seen[a,b]=True
  c=np.zeros(30,int)
  while True:
   if len(steps)>=100:return n+len(steps),-2,np.full(30,-1),steps,prior
   obs=f(u[a],v[b])
   y=np.square(delta+cam[j,0,u[a],1]-obs).sum(1).argmin()
   steps.append((a,b,y));c[y]+=1
   if c[y]-np.partition(c,-2)[-2]>=h:break
  extra.append((B,R,a,b,y))
def solve(s):
 tic=time.time();dest=Path(f'raw/bridge30_{s}.npz')
 if dest.exists():return
 f=dense(f'raw/bound30_{s}.npz')
 model=dense(f'models/letters_{s}.npz');bank=dense(f'models/terms_{s}.npz')
 cam=dense(where/f'boundInput_{s}.npz')['frames']
 delta=execute(bank['write'],model);ix=f['inputID']
 lang=dense(where/f'boundText_{s}.npz');data=[]
 for j in range(64):
  G=lang['guard'][j];T=lang['rule'][j]
  u,v=ix[j].argsort(1)
  for name in ['none','ten','quarter','concentrated']:
   hs=[4]if name!='concentrated'else[4,12]
   for h in hs:
    if h==4:
     q=(f['panel']==j)&(f['h']==h)&(f['event']==name)
     num,m,c,w,L=[f[z][q][0]for z in ('cost','distinct','accepted','code','trace')]
     record=(num,m,c,w,L[:num])
    else:
     read=observer(s,j,name)
     def answer(a,b):
      return int(np.square(delta+cam[j,0,u[a],1]-read(u[a],v[b])).sum(1).argmin())
     record=attempt(G,T,answer,h,budget=1000)
    total,status,code,follow,prior=third(s,j,name,h,record,G,T,cam,delta,ix)
    proof=np.full((1100,3),-1,'i2')
    proof[:record[0]]=record[4]
    if len(follow):proof[record[0]:total]=follow
    witness=np.full((2,30),-1,'i2')
    if len(prior)>=2:witness[:]=prior[:2]
    data.append((j,name,h,record[0],record[2],total,status,code,proof,len(prior),witness))
 keys=['panel','kind','h','before','first','total','status','code','proof','alternatives','witness']
 np.savez_compressed(dest,**dict(zip(keys,map(np.stack,zip(*data)))))
 print(s,round(time.time()-tic,1),flush=True)
if __name__=='__main__':
 for s in range(6201,6209):solve(s)

