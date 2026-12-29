from robot import *
import json
# Offline split audit only. No information is returned to training or inference.
def audit(task):
 e=environment(task)
 rows=[]
 try:
  with h5py.File(here/f'data/{task}.hdf5') as f:
   for i in range(50):
    events=[]
    for state in f[f'data/demo_{i}/states'][:]:
     e.set_state(state); e.env.sim.forward()
     c=e.env._eval_predicate(['close','white_cabinet_1_bottom_region'])
     b=e.env._eval_predicate(['in','akita_black_bowl_1','white_cabinet_1_bottom_region'])
     events.append((c,b))
    c,b=np.array(events,dtype=bool).T
    rows.append(dict(episode=i,steps=len(c),close=int(c.sum()),inside=int(b.sum()),both=int((c&b).sum()),ordered=bool((np.maximum.accumulate(b)&c).any())))
 finally:e.close()
 print(task,len(rows),sum(x['steps']for x in rows),{k:sum(bool(x[k])for x in rows)for k in ('inside','close','both','ordered')},flush=True)
 return rows
if __name__=='__main__':
 out={task:audit(task)for task in ['bowl','close','combo']}
 Path('runs/split_check.json').write_text(json.dumps(out,indent=1))
