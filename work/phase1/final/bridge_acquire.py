"""Separate no-label camera calibration, no policy import or cross-view image pairs."""
from bridge_sim import Trial,calibrate
from bridge_design import *
import time,numpy as np
def main():
 dest=D/'adapt';dest.mkdir(exist_ok=True)
 info=checkplan();source=read(P/'lock_bridge_cal.json')
 for p,d in source.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d,p
 ts=time.time();errors=[]
 for j,a in enumerate(info):
  out=dest/(a['key']+'.npz')
  if out.exists():
   with np.load(out,allow_pickle=False)as f:assert f['obs'].shape==(16,2,6,128,128,3)
   continue
  world=None
  try:
   world=Trial('pot',a['case'])
   x=calibrate(world,a)
   assert x.shape==(16,2,6,128,128,3)
   tmp=out.with_suffix('.temp.npz')
   np.savez_compressed(tmp,obs=x)
   tmp.replace(out)
   print(j,a['key'],a['case'],round(time.time()-ts,1),flush=True)
  except Exception as err:
   print('infrastructure failure',a['key'],type(err).__name__,str(err)[:300],flush=True);errors.append(a['key'])
   if len(errors)>=2:raise
  finally:
   if world is not None:world.close()
 print('done',errors,flush=True)
if __name__=='__main__':main()

