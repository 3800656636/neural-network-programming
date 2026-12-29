"""Independent simulator. Knows the ground truth event codes, never used by the learner."""
from stats36 import *
def programs(r):
 prev=set()
 for source,key in [('closed_vault','mapping'),('private_vault','law'),('soft_vault','law')]:
  prev|=set(map(tuple,np.load(f'data/{source}_6101.npz')[key].reshape(-1,8)))
 for source,key in [('teach','rules'),('caldrift','program')]:
  prev|=set(map(tuple,np.load(f'raw/{source}_6101.npz')[key].reshape(-1,8)))
 new=[]
 for j in range(128):
  row=[]
  for b in range(2):
   while True:
    q=r.permutation(8)
    if tuple(q)not in prev and(not b or np.all(q!=row[0])):break
   row.append(q);prev.add(tuple(q))
  new.append(row)
 return np.stack(new).reshape(64,2,2,8),np.stack([r.permutation(8)<4 for _ in range(128)]).reshape(64,2,8)
def run():
 m,g=programs(np.random.default_rng(162816600))
 n=192
 for s in range(6101,6109):
  rng=np.random.default_rng(61955428+s)
  sim=np.load(f'data/vault_{s}.npz')
  words=np.load(f'data/judge_stories_{s}.npz')['vocabulary']
  vec=sim['movement'][words.argsort()]@sim['axes']
  names=np.sort(words)
  a,b,alt=rng.integers(8,size=(3,64,n))
  h=rng.integers(2,size=(64,n))
  j=np.arange(64)[:,None]
  z=m[j,h,g[j,h,a].astype(int),b]
  base=rng.uniform(-55,55,(64,n,2,2))@sim['axes']+sim['shift']+rng.normal(0,.011,(64,n,2,12))
  old=base-vec[np.stack([a,b],2)]+rng.normal(0,.016,base.shape)
  cam=np.stack([old,base],-2).astype('f')
  new=rng.normal(0,.016,(64,n,12))+base[:,:,0]
  corrupt=rng.uniform(0,1,size=(64,n))
  future=np.stack([new+vec[row]for row in [z,np.where(corrupt<.10,alt,z),np.where(corrupt<.25,alt,z),alt,b]]).astype('f')
  code=np.array([['若'+names[i]+'则'+names[v]for i,v in enumerate(row)]for row in m.reshape(-1,8)]).reshape(-1,2,8)
  np.savez_compressed(f'data/mb_text_{s}.npz',correct=code,groups=np.stack([names[v]for v in g.reshape(-1,8)]))
  np.savez_compressed(f'data/mb_frames_{s}.npz',camera=cam,future=future)
  np.savez_compressed(f'data/mb_vault_{s}.npz',order=names,program=m,group=g,initialA=a,initialB=b,law=h,true=z,alt=alt,noise=corrupt)
  print(s,cam.shape,flush=True)
if __name__=='__main__':run()
