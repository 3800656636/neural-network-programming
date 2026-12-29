"""Frozen FSDD listener receives a shuffled single-speaker pool. No outcome fields enter the runner."""
import numpy as np, torch, time
from voice_extract import load
from pathlib import Path
torch.set_num_threads(1)
F=Path('data/audio60');R=Path('raw/audio60')
@torch.inference_mode()
def read():
 tic=time.time()
 for fold in range(6):
  models=[load(fold),load(fold,'_start')]
  for s in range(fold+1,61,6):
   dest=R/f'heard_{s}.npz'
   if dest.exists():continue
   x=torch.from_numpy(np.load(F/f'mel_{s}.npy'))
   records={}
   for name,m in zip(['self','random'],models):
    batch=[m(w)for w in x.split(64)]
    y,p=[torch.cat(u)for u in zip(*batch)]
    records[name]=p.numpy()
    assert p.shape==(500,3,48)
    if name=='self':
     records['reconstruction']=y.numpy()
     torch.testing.assert_close(y[:64],m(x[:64],p[:64])[0])
   np.savez(dest,**records)
  print(fold,round(time.time()-tic,2),flush=True)
if __name__=='__main__':read()
