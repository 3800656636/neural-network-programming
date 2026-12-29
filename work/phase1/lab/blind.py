"""Produce anonymous trajectories. Only this packaging and the final scorer see source IDs."""
import numpy as np,h5py
from pathlib import Path
L=Path('lab');D=L/'source/blind';D.mkdir(exist_ok=True)
def pack():
 ranks=[]
 rng=np.random.default_rng(312)
 for split,start,stop in [('fit',0,40),('dev',40,45),('audit',45,50)]:
  tasks=[(name,i)for name in ('bowl','close')for i in range(start,stop)]
  rng.shuffle(tasks)
  for j,(name,i) in enumerate(tasks):
   with h5py.File('data/'+name+'.hdf5')as f:
    t=f[f'data/demo_{i}'];u=t['actions'][:].astype('f')
    ob=t['obs'];pos=ob['ee_pos'][:];ori=ob['ee_ori'][:];grip=ob['gripper_states'][:]
    # No task summaries, labels, text, simulator coordinates or rewards.
    with np.load(f'data/{name}_z/{i}.pca.npz')as z:
     np.savez(D/f'{split}{j}.npz',x=z['x'],a=z['a'],pos=pos,ori=ori,grip=grip,u=u)
    ranks.append([split,str(j),name,str(i)])
 (L/'record/scorer_only.csv').write_text('\n'.join(','.join(r)for r in ranks))
if __name__=='__main__':pack()

