"""Unlabeled clean-only development starts. Independent of all official episodes."""
from calibrate import *
def acquire(key,n):
 e=Trial(key);dst=D/'fresh';dst.mkdir(exist_ok=True)
 try:
  start=time.time()
  for i in range(n):
   f=dst/f'{key}{i}.npz'
   if f.exists():continue
   e.reset(75100+i,'sample')
   state=e.e.get_sim_state()
   x=e.observe()
   a=Arm(e.obs,e.step);center(a,key);paired=look(e)
   np.savez_compressed(f,state=state,wide=x,near=paired)
   if i%6==0:print(key,i,e.init_hash[:10],round(time.time()-start,1),flush=True)
 finally:e.close()
if __name__=='__main__':
 for k in sys.argv[1:]:acquire(k,24)
