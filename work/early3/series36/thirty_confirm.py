from thirty_feedback import *
from thirty_closed import closed,covers
def robust(G,T,source,level,limit=220):
 hist=[];log=[];seen=np.zeros((30,30),bool)
 counts=np.zeros((30,30,30),int)
 allow=covers(30,T)
 def ask(a,b):
  c=counts[a,b]
  while True:
   r=c.sum()
   if r>0 and (level==1 or(c.max()>=level and c.max()-np.partition(c,-2)[-2]>=2)):return c.argmax()
   if r>=len(source)or len(hist)>=limit:return None
   y=source[r,a,b]
   c[y]+=1;hist.append((a,b,y,r))
 def insert(a,b):
  z=ask(a,b)
  if z is None:return False
  seen[a,b]=True;log.append((a,b,z));return True
 def result(code):return len(hist),code,np.full(30,-1),hist
 for j in range(30):
  if not insert(j,j):return result(-2)
 while True:
  c,w=closed(30,log,G,T,allow)
  if c==1:return len(hist),1,w[0],hist
  if c==0 and level==2:
   orig=log;log=[];level=3
   for a,b,_ in orig:
    if not insert(a,b):return result(-2)
   continue
  if c!=2:return result(c)
  z=separate(G,T,*w,seen)
  if z is None:return result(c)
  if not insert(*z):return result(-2)
def run_seed(phase,s,count=64):
 dest=Path(f'raw/vcheck30_{phase}_{s}.npz')
 if dest.is_file() and count==64:return
 f=dense(where/f'{phase}Language_{s}.npz')
 G,T,G2,T2=[f[x]for x in ['guard','rule','doubleG','doubleT']]
 data=probes(s,phase);rng=np.random.default_rng(s+(94954112 if phase=='fresh'else 78128681))
 t0=time.time();rows=[]
 for j in range(count):
  y=data['clean'][j];idx=rng.permutation(900)
  g,t=G[j],T[j]
  def save(name,res):
   steps,k,addr,proof=res
   evidence=np.full((220,4),-1,dtype=np.int16)
   evidence[:len(proof)]=np.array(proof)
   rows.append((j,name,steps,k,addr,evidence))
  for name,r in [('random40',40),('random60',60),('random88',88),('diag40',40),('diag60',60),('cover',88)]:
   if name.startswith('diag'):
    u=[(i,i)for i in range(30)]+[((i+1)%30,i)for i in dict.fromkeys(idx%30)]
    log=[(a,b,y[0,a,b])for a,b in u[:r]]
   else:log=query(30,lambda a,b:y[0,a,b],name,idx)
   k,w=closed(30,log,g,t)
   save(name,(r,k,w[0]if k==1 else np.full(30,-1),[(*z,0)for z in log]))
  save('clean',robust(g,t,y,1,88))
  save('copy',robust(G2[j],T2[j],y,1,88))
  save('unrelated',robust(G[(j+1)%64],T[(j+1)%64],y,1,88))
  if phase=='robust':
   save('near',robust(f['nearG'][j],f['nearT'][j],y,1,88))
   nearG,nearT=f['nearG'][j],f['nearT'][j]
   log=query(30,lambda a,b:y[0,a,b],'random88',idx)
   k,w=closed(30,log,nearG,nearT)
   save('nearRandom',(88,k,w[0]if k==1 else np.full(30,-1),[(*z,0)for z in log]))
  for kind in ('ten','quarter'):
   for v in (2,3):
    save(kind+str(v),robust(g,t,data[kind][j],v))
   if phase=='robust':
    for v in ('adaptive','5'):
     save('old'+kind+v,adaptive(g,t,data[kind][j],v,220))
 keys=['panel','method','cost','found','code','proof']
 pack=dict(zip(keys,map(np.stack,zip(*rows))))
 if count==64:np.savez_compressed(dest,**pack)
 print(phase,s,round(time.time()-t0,2),[(m,int((pack['found'][pack['method']==m]==1).sum()))for m in np.unique(pack['method']).tolist()],flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:run_seed('robust',6200,int(sys.argv[1]))
 else:
  for phase in ['fresh','robust']:
   for s in range(6201,6209):run_seed(phase,s)
