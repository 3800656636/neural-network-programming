from thirty_complete import solve
from stats36 import *
import time
def perm_pairs(n,order,kind):
 if kind=='random':return list(order)
 if kind=='diag':return [(i,i)for i in range(n)]+[((i+1)%n,i)for i in dict.fromkeys(order[:,1])]
 if kind=='star':return [(i,0)for i in range(n)]+[(1,i)for i in range(1,n)]
def run(s,limit=64):
 z=dict(np.load(f'raw/resolve30_{s}.npz'))
 w=np.load(f'data/words30/language_{s}.npz');G=w['guard'];T=w['rule'];G2=w['doubleG'];T2=w['doubleT']
 tic=time.time();result=[]
 for j in range(limit):
  def data(k):return z['chosen'][(z['mode']==k)&(z['panel']==j)][0,:z['queries'][(z['mode']==k)&(z['panel']==j)][0]]
  rec=data('random900');order=rec[:,:2]
  grid=np.zeros((30,30),int);grid[tuple(order.T)]=rec[:,2]
  for ty,idx in [('random',[40,50,60,70,88,120]),('diag',[40,50,60]),('active',[59,88]),('double',[88])]:
   edges=perm_pairs(30,order,ty)if ty in ('random','diag')else data('active')[:,:2]
   for n in idx:
    records=[(int(a),int(b),int(grid[a,b]))for a,b in edges[:n]]
    a,t=(G2[j],T2[j])if ty=='double'else(G[j],T[j])
    c,ans=solve(30,records,a,t)
    v=np.array(ans)if len(ans)else np.full((2,30),-1)
    result.append((j,ty,n,c,v[0],v[-1]))
 keys=['panel','kind','budget','count','code','witness']
 d=dict(zip(keys,map(np.stack,zip(*result))))
 if limit==64:np.savez_compressed(f'raw/complete30_{s}.npz',**d)
 print(s,limit,round(time.time()-tic,3),[(m,n,(d['count'][(d['kind']==m)&(d['budget']==n)]==1).sum().item())for m,n in dict.fromkeys(zip(d['kind'].tolist(),d['budget'].tolist()))],flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:run(6200,int(sys.argv[1]))
 else:
  for s in range(6201,6209):
   if not Path(f'raw/complete30_{s}.npz').exists():run(s)

