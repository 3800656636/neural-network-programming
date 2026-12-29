# The deployment directory has no compiler, names, teacher examples, observations for learning or judge.
import numpy as np,torch
torch.set_num_threads(1)
@torch.inference_mode()
def run():
 m=torch.jit.load('sensor.pt',map_location='cpu')
 inp=torch.tensor(np.load('input.npz')['initial'])
 d=np.load('memory.npz');raw=torch.tensor(d['raw'])
 res={}
 for name in d.files:
  if name in ('raw',):continue
  rule=torch.from_numpy(d[name].astype(np.int64)).repeat_interleave(8,0)
  rows=torch.arange(len(rule));z=inp;trace=[];route=[]
  steps=128 if name in ('correct_0','wrong_64','wrong_0','none_64','raw_correct','raw_wrong') else 16
  for _ in range(steps):
   if name.startswith('raw_'):
    k=torch.cdist(z[:,1]-z[:,0],raw).argmin(1)
    y=z[:,1]+raw[rule[rows,k]]
   else:y,k=m(z,rule)
   trace.append(y-z[:,1]);route.append(k)
   z=torch.stack([z[:,1],y],1)
  res[name+'_delta']=torch.stack(trace).numpy()
  res[name+'_addr']=torch.stack(route).byte().numpy()
 np.savez_compressed('response.npz',**res)
if __name__=='__main__':run()

