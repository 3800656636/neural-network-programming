"""Simulator process. Only returns images during decisions, offline state summaries on stop."""
from world import *
from calibrate import Arm,center,look,targets
from motor import execute
from extra import metadata
import traceback
def serve(root):
 sim=None;old=None
 lib4=read(Path('lab/memory/templates_A.json'))
 def send(x):print('@@'+json.dumps(x,ensure_ascii=False,default=lambda o:o.tolist()),flush=True)
 def snap(x):np.save(root/'ob.npy',x)
 try:
  for line in sys.stdin:
   q=json.loads(line);op=q['op']
   try:
    if op=='reset':
     now=(q['scene'],q['case'])
     if now!=old:
      if sim is not None:sim.close();sim=None
      old=None;sim=Trial(*now);old=now
     sim.reset(q['index'],q['split']);sim.vid=q['vid']
     arm=None;wide=sim.observe();snap(wide);send({})
    elif op=='approach':
     arm=Arm(sim.obs,sim.step);center(arm,q['bank']);pair=look(sim)
     snap(pair);send({})
    elif op=='act':
     k=q['choice'];key=q['key'];shift=q['shift']
     tic=sim.n
     if key=='tri' and k<3:
      if k==2:
       arm=Arm(sim.obs,sim.step);arm.execute(k)
      else:
       assert arm is not None
       arm.plan(k,shift);arm.move(7);arm.move(8);arm.move(9,v=.005);arm.move(10,v=.004,hold=4)
       arm.lift();arm.finish()
     elif key=='k4'and k<2:
      pol=lib4[k];extra=np.zeros(3)
      if q['aux']<2 and q['aux']!=k:
       y=np.asarray(lib4[q['aux']]['mean'])[:,:3];extra=(y[-1]-y[round(.55*(len(y)-1))])*q['rate']
      execute(sim.obs,sim.step,pol,shift,{'push':[0.,.04,0.],'drop':extra})
     arm=None;snap(sim.observe());send(dict(ticks=sim.n-tic))
    elif op=='finish':
     v=sim.score()
     if sim.vid:np.save(root/'replay.npy',np.stack([*sim.snap,sim.rgb()]))
     send(dict(**v,renderer=metadata(sim)))
    elif op=='end':return
    else:raise ValueError(op)
   except Exception as e:
    send(dict(error=traceback.format_exc()))
    if sim is not None:sim.close();sim=None
    old=None
 finally:
  if sim is not None:sim.close()
if __name__=='__main__':serve(Path(sys.argv[1]))
