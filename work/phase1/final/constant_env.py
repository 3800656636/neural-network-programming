"""Isolated RGB simulator. No wrist rendering. Only turn, approach and carry primitives."""
from bridge_sim import Trial,Arm,spawn,metadata
from calibrate import center
from constant_plan import configs,Path
import sys,numpy as np,json,traceback
def serve(root):
 sim=None;previous=None
 cards={x['key']:x for x in configs()}
 def emit(v):print('@@'+json.dumps(v),flush=True)
 def snap(rgb):np.save(root/'ob.npy',rgb);emit({})
 try:
  for line in sys.stdin:
   try:
    q=json.loads(line);op=q['op']
    if op in ('reset','cal'):
     card=cards[q['key']];cid=card['case']
     if previous!=cid:
      if sim is not None:sim.close();sim=None
      previous=None
      sim=Trial('pot',cid);previous=cid
     if op=='cal':
      batch=[]
      for seed in card['fit']:
       spawn(sim,seed);sim.observe()
       Arm(sim.obs,sim.step).execute(2);batch.append(sim.observe())
      snap(np.stack(batch))
     else:
      assert q['seed']in card['tests']
      spawn(sim,q['seed']);sim.vid=q['video'];snap(sim.observe())
    elif op=='turn':
     Arm(sim.obs,sim.step).execute(2);snap(sim.observe())
    elif op=='carry':
     a=Arm(sim.obs,sim.step);center(a,'cup')
     for j in range(2):sim.step(np.r_[np.zeros(6),-1])
     a.plan(0,q['offset']);a.move(7);a.move(8);a.move(9,v=.005);a.move(10,v=.004,hold=4)
     a.lift();a.finish();sim.observe()
     emit({})
    elif op=='end':
     if sim.vid:np.save(root/'replay.npy',np.stack([*sim.snap,sim.rgb()]))
     emit(dict(**sim.score(),renderer=metadata(sim)))
    else:raise ValueError(op)
   except BaseException:
    emit(dict(error=traceback.format_exc()))
    if sim is not None:sim.close();sim=None
    previous=None
 finally:
  if sim is not None:sim.close()
if __name__=='__main__':serve(Path(sys.argv[1]))
