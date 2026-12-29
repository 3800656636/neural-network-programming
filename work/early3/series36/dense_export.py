from sensor import *
from cold_make import base
torch.set_num_threads(1)
@torch.inference_mode()
def export():
 for s in seeds:
  m=get(s)
  key,v,uncal,scale=base(s)
  weights={k:t.numpy() for k,t in m.state_dict().items()}
  assert sum(t.size for t in weights.values())==9508
  np.savez_compressed(f'models/dense_{s}.npz',key=key.numpy(),write=v.numpy(),center=uncal.numpy(),scale=scale.numpy(),**weights)
  print(s,len(weights),flush=True)
if __name__=='__main__':export()
