"""Factual and paired branch experiment. All physical labels are serialized at END only."""
from probegrip import *
from calibrate import center,look
def service(d):
 e=Trial('cup')
 def emit(a):print('@@'+json.dumps(a,default=lambda x:x.tolist()),flush=True)
 def send(x):np.save(d/'ob.npy',x);emit({})
 try:
  for line in sys.stdin:
   r=json.loads(line);op=r['op']
   if op=='reset':
    i=r['i'];e.reset(i,'sample');e.vid=r['vid'];trace=[]
    witness=Witness(e,names['cup']);send(e.observe())
   elif op=='start':
    a=Arm(e.obs,e.step);attempt(a,'cup',np.array(r['offset']))
    send(Camera(e).observe(witness=witness));trace.append(witness.summary())
   elif op=='retry':
    # Open in place and return to the starting pose, then observe again.
    a.hold(-1,10);a.move(0,hold=5);send(e.observe())
   elif op=='locate':
    a=Arm(e.obs,e.step);center(a,'cup');send(look(e))
   elif op=='grasp':
    a.plan(0,r['offset']);a.move(7);a.move(8);a.move(9,v=.005);a.move(10,v=.004,hold=4);a.lift()
    a.plan(0,(0.,0.));a.move(15,1,hold=5)
    witness.audit=[]
    send(Camera(e).observe(witness=witness));trace.append(witness.summary())
   elif op=='finish':
    if r['deliver']:a.finish()
    for _ in range(10):e.step(np.r_[np.zeros(6),-1])
    if e.vid:np.save(d/'replay.npy',np.stack([*e.snap,e.rgb()]))
    emit(dict(**e.score(),physical=trace))
   else:raise ValueError(op)
 finally:e.close()
if __name__=='__main__':service(Path(sys.argv[1]))
