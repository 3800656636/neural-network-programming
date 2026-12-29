from thirty_complete import solve
from thirty_solve import where,query
from frozen_numpy import *
from stats36 import *
import time
def probes(s,phase='fresh'):
 model=dense(f'models/letters_{s}.npz');bank=dense(f'models/terms_{s}.npz')
 mark='fb'if phase=='fresh'else'rb'
 cam=dense(where/f'{phase}Input_{s}.npz')['frames']
 ids=(unit(sensor(cam.reshape(-1,2,12),model).reshape(-1,72))@bank['key'].T).argmax(1).reshape(64,2,30)
 assert (np.sort(ids,axis=2)==np.arange(30)).all()
 generated=execute(bank['write'],model)
 inputs={}
 for name in ['clean','ten','quarter']:
  a=np.load(where/f'{mark}_{s}_{name}.npy',mmap_mode='r')
  series=[]
  for p in a:
   y=p-cam[:,0,:,None,1]
   est=(2*y@generated.T-(generated**2).sum(1)).argmax(-1)
   row=np.stack([grid[u.argsort()][:,v.argsort()]for grid,(u,v)in zip(est,ids)])
   series.append(row)
  inputs[name]=np.stack(series,1)
 return inputs
def separate(G,T,x,y,visited):
 def output(z):
  ids=np.full(len(G),-1)
  ids[z]=np.arange(len(z))
  return ids[T[G[z][:,None],z[None]]]
 a,b=output(x),output(y)
 diff=((a!=b)|(a<0)|(b<0))&~visited
 if not diff.any():return None
 score=diff.sum(0)[None,:]+diff.sum(1)[:,None]
 return np.unravel_index(np.where(diff,score,-1).argmax(),a.shape)
def adaptive(G,T,source,mode='clean',limit=88):
 hist=[];log=[];used=np.zeros((30,30),bool);counts=np.zeros((30,30,30),int)
 fixed=mode.isdigit()
 level=1 if mode=='clean'else 2
 def result(i):
  return len(hist),i,np.full(30,-1),hist
 def acquire(a,b):
  c=counts[a,b]
  while True:
   r=c.sum()
   if (r>=int(mode)if fixed else c.max()>=level):return c.argmax()
   if r>=min(2*level+1,len(source))or len(hist)>=limit:return None
   y=source[r,a,b]
   c[y]+=1
   hist.append((a,b,y,r))
 def add(a,b):
  val=acquire(a,b)
  if val is None:return False
  used[a,b]=True;log.append((a,b,val));return True
 for i in range(30):
  if not add(i,i):return result(-2)
 while True:
  k,w=solve(30,log,G,T)
  if k==1:return len(hist),k,w[0],hist
  if k==0 and level==2 and not fixed:
   level=3
   old=log;log=[]
   for a,b,_ in old:
    if not add(a,b):return result(-2)
   continue
  if k!=2:return result(k)
  z=separate(G,T,*w,used)
  if z is None:return result(2)
  if not add(*z):return result(-2)
def run_seed(s,n=64):
 folder=Path(f'raw/fresh30_{s}.npz')
 if folder.exists()and n==64:return
 tic=time.time()
 lang=dense(where/f'freshLanguage_{s}.npz');G,T,G2,T2=[lang[x]for x in ['guard','rule','doubleG','doubleT']]
 data=probes(s);rng=np.random.default_rng(94954112+s)
 rows=[]
 for j in range(n):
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
   k,w=solve(30,log,g,t)
   save(name,(r,k,w[0]if k==1 else np.full(30,-1),[(*z,0)for z in log]))
  for kind in ('clean','ten','quarter'):
   modes=['clean']if kind=='clean'else ['adaptive','1','3','5']
   for label in modes:
    arg=adaptive(g,t,data[kind][j],label,88 if kind=='clean'else 220)
    save(kind+'_'+label,arg)
  save('copy',adaptive(G2[j],T2[j],y))
  save('unrelated',adaptive(G[(j+1)%64],T[(j+1)%64],y))
 keys=['panel','method','cost','found','code','proof']
 out=dict(zip(keys,map(np.stack,zip(*rows))))
 if n==64:np.savez_compressed(folder,**out)
 print(s,round(time.time()-tic,2),[(w,int((out['found'][out['method']==w]==1).sum()),round(float(out['cost'][out['method']==w].mean()),1))for w in np.unique(out['method']).tolist()],flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:run_seed(6200,int(sys.argv[1]))
 else:
  for s in range(6201,6209):run_seed(s)

