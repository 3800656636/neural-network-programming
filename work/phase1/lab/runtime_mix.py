"""Isolated simulator. Accept anonymized option IDs only; policy code has no predicate input."""
from arena import Arena
from motor import execute,read
from pathlib import Path
import numpy as np,json,sys
from PIL import Image
def run(root,key):
 env=Arena('combo');policies=read(Path('lab/memory')/f'templates_{key}.json')
 env.pruned=np.load('lab/source/init.npy')
 def send(x):
  print('@@'+json.dumps(x,default=lambda z:z.tolist()),flush=True)
 def record():
  if show:snaps.append(env.capture())
 def sense():
  return env.obs()
 def step(u):
  y=env.step(u)
  if show and env.frame%14==0:snaps.append(env.capture())
  return y
 def observe():
  frames=[]
  for j in range(10):
   env.step(np.array([0.,0.,0.,0.,0.,0.,-1.]))
   if j%4 in (0,1):frames.append(env.capture())
  if show:snaps.append(frames[-1])
  np.save(root/'input.npy',np.stack(frames))
 try:
  for line in sys.stdin:
   msg=json.loads(line)
   if msg['op']=='reset':
    env.reset(msg['index'],msg['pool'],view=msg['view']);show=msg.get('show',False);snaps=[]
    observe();send({})
   elif msg['op']=='call':
    k=msg['option'];start=env.frame
    if k==len(policies):
     observe();send(dict(width=float(sense()[-1]),length=env.frame-start))
    else:
     pol=policies[k]
     aux=msg.get('aux',len(policies));ratio=float(msg.get('ratio',0.))
     # Blend the terminal displacement from a second independent primitive.
     # The decoder sends IDs and a recovered effect, never a word or a requested blend factor.
     extra=np.zeros(3)
     if 0<=aux<len(policies) and aux!=k:
      path=np.array(policies[aux]['mean'])[:,:3]
      extra=(path[-1]-path[round(.55*(len(path)-1))])*ratio
     result=execute(sense,step,pol,msg['offset'],{'push':[0.,.04,0.],'drop':extra})
     observe()
     send(dict(width=result['width'],length=env.frame-start,extra=extra.tolist()))
   elif msg['op']=='score':
    # Called only after the program has terminated. Does not affect the session.
    if show:np.save(root/'snaps.npy',np.stack(snaps))
    send(env.report())
   else:raise ValueError('invalid command')
 finally:env.close()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])


