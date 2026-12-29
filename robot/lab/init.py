"""Extract official simulator initial conditions. Never used by the policy for decisions."""
import torch,numpy as np
from pathlib import Path
ls=Path('LIBERO-master/libero/libero/init_files/libero_10')
def safe(p):
 with torch.serialization.safe_globals([(np._core.multiarray._reconstruct,"numpy.core.multiarray._reconstruct"),np.dtype,np.ndarray,type(np.dtype(np.float64))]):
  a=torch.load(p,weights_only=True,map_location='cpu')
 a=np.asarray(a)
 assert a.ndim==2 and np.isfinite(a).all()
 return a
if __name__=='__main__':
 for typ in ['init','pruned_init']:
  p=next(ls.glob('KITCHEN_SCENE4*.'+typ))
  arr=safe(p)
  print(p,len(arr),arr.shape)
  print(arr[0].round(4))
  np.save('lab/source/'+typ+'.npy',arr)

