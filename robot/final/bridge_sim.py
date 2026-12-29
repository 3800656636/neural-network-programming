"""Single-camera supplementary LIBERO-Plus program. RGB returned only at decision times.
The actor has no access to case, object state, mode, injected first-reach fault or physical scoring.
Every calibration attempt stops after release at the probe pose, never placing or turning on the stove.
"""
from probegrip import *
from bridge_design import checkplan
from extra import metadata
import random,traceback
def spawn(e,seed):
 # Draw a fresh state from the BDDL sampler, independently of all official pruned_init files.
 e.e.env.deterministic_reset=False
 np.random.seed(seed);random.seed(seed);e.e.seed(seed)
 e.e.reset()
 e.e.env.deterministic_reset=True
 e.known=np.asarray([e.e.get_sim_state()])
 e.reset(0)
def disturbance(seed,stress,training=False):
 rng=np.random.default_rng(19103+seed*571 if training else 19283+seed*131)
 theta=rng.uniform(0,2*np.pi)
 dist=rng.uniform(.046,.078)if training else rng.uniform(.042,.070)
 return np.array([np.cos(theta),np.sin(theta)])*dist*int(stress)
def calibrate(e,plan):
 # Only RGB and its paired release response are serialized. Order anonymized before inference.
 src=plan['fit'];n=len(src);poses=[]
 for i,seed in enumerate(src):
  spawn(e,seed);e.observe()
  a=Arm(e.obs,e.step)
  attempt(a,'cup',disturbance(seed,i%2,True))
  cam=Camera(e);first=cam.observe()
  for h in range(4):e.step(np.array([0.,.32,0.,0.,0.,0.,1.]))
  opened=cam.observe(count=14,grip=-1)[-6:]
  poses.append([first,opened])
 order=np.random.default_rng(src[-1]*17).permutation(n)
 return np.asarray(poses,dtype=np.uint8)[order]
def serve(root):
 e=None;old=None
 specs={r['key']:r for r in checkplan()}
 def emit(r):print('@@'+json.dumps(r,default=lambda x:x.tolist()),flush=True)
 def send(v):np.save(root/'ob.npy',v);emit({})
 try:
  for line in sys.stdin:
   try:
    r=json.loads(line);op=r['op']
    if op in ['reset','adapt','demo']:
     spec=specs[r['key']];cid=spec['case']
     if old!=cid:
      if e is not None:e.close();e=None
      old=None;e=Trial('pot',cid);old=cid
     if op=='adapt':
      send(calibrate(e,spec));continue
     if op=='demo':assert not cid
     seed=r['seed'];stress=r['stress']
     if op=='reset':assert seed in spec['tests']
     spawn(e,seed);e.vid=r.get('vid',False)
     witness=Witness(e,'moka_pot_1');observations=[];j=0
     send(e.observe())
    elif op=='rotate':
     a=Arm(e.obs,e.step);a.execute(2);send(e.observe())
    elif op=='lift':
     assert j<2
     a=Arm(e.obs,e.step);attempt(a,'cup',disturbance(seed,stress and j==0))
     witness.audit=[]
     rgb=Camera(e).observe(witness=witness)
     observations.append(witness.summary());j+=1;send(rgb)
    elif op=='release_return':
     assert j==1
     a.hold(-1,10);a.move(0,hold=5)
     send(e.observe())
    elif op=='end_trial':
     if r['deliver']:a.finish()
     for _ in range(10):e.step(np.r_[np.zeros(6),-1])
     if e.vid:np.save(root/'replay.npy',np.stack([*e.snap,e.rgb()]))
     emit(dict(**e.score(),renderer=metadata(e),diagnosis=observations,offset=disturbance(seed,stress)))
    else:raise ValueError(op)
   except BaseException:
    emit(dict(error=traceback.format_exc()))
    if e is not None:e.close();e=None;old=None
 finally:
  if e is not None:e.close()
if __name__=='__main__':serve(Path(sys.argv[1]))

