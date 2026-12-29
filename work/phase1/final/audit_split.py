"""Post hoc overlap audit only. Never imported by a compiler, learner or actor."""
from registry import *
import h5py,numpy as np
def run():
 rows={};loc=[];allD=[]
 for t in ('stove','cup','pan','bowl','close','combo'):
  with h5py.File(f'data/{t}.hdf5','r')as h:
   g=h['data'];n=len(g)
   row=rows[t]=dict(info=json.loads(g.attrs['problem_info']),episodes=n,shape=list(g['demo_0/states'].shape))
   assert len(g)==50
   if t in ('cup','pan','stove'):
    q=np.stack([g[f'demo_{i}/states'][0]for i in range(n)])
    loc.append(q[:40]);allD.append(q)
 assert all(not Path(f'data/{k}.hdf5').exists()for k in ['pot','fry'])
 assert 'black bowl'in rows['combo']['info']['language_instruction']
 coords=[10,11,17,18]
 def measure(u,v):
  a=(u[:,None]-v[None,:])
  diff=np.linalg.norm(a[:,:,coords].reshape(len(u),len(v),2,2),axis=-1)
  near=diff.max(2).min(1)*1e3
  return dict(unique=len({hashlib.sha256(x.tobytes()).digest()for x in u}),full_state_repeated=int(np.isclose(a,0,rtol=0,atol=1.e-10).all(-1).any(1).sum()),
    both_objects_within_1mm=int((near<=1.).sum()),both_within_5mm=int((near<=5.).sum()),nearest_mm=float(near.min()),median_mm=float(np.median(near)))
 tests={k:np.load(D/'init'/f'{k}.npy')for k in ['pot','fry']}
 comparisons={k:dict(train=measure(u,np.concatenate(loc)),all_demos=measure(u,np.concatenate(allD)))for k,u in tests.items()}
 comparisons['cross']=measure(tests['pot'],tests['fry'])
 results=dict(local_demo_inventory=rows,selection='Post hoc maximum of the two center distances in the simulator xy plane. Before vs after settling differ slightly. This test cannot exclude hidden visual pretraining overlap.',indices=coords,compare=comparisons)
 print(comparisons)
 save(R/'data_inventory.json',results)
if __name__=='__main__':run()

