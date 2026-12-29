import time,os,subprocess
class Pacer:
 # Cooperative GPU duty limit. No driver/power setting changes.
 def __init__(self):
  self.ratio=float(os.environ.get('GPU_FRACTION','.60'))
  self.last=time.perf_counter();self.length=0;self.dropped=0;self.temp=0;self.watch=self.last
 def tick(self,i):
  import torch
  if self.ratio>=1 or i%16:return
  torch.cuda.synchronize()
  now=time.perf_counter()
  if now-self.watch>6:
   self.watch=now
   try:
    self.temp=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=3,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).strip().splitlines()[0])
   except Exception:pass
  duty=min(self.ratio,.28 if self.temp>=85 else .45 if self.temp>=82 else 1.)
  pause=min(4.,max(0.,(now-self.last)*(1./duty-1.)))
  if pause>0:time.sleep(pause)
  self.dropped+=pause
  self.last=time.perf_counter()

