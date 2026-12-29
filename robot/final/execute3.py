"""Live GPU-simulator loop. Observer reads current visual history only."""
import os,sys,json,subprocess,tempfile,time,numpy as np
from pathlib import Path
from registry import *
from operator3 import Machine
from collections import Counter
class Client:
 def __init__(self,plus=False,script='service.py'):
  self.t=tempfile.TemporaryDirectory(dir='final/trials');self.root=Path(self.t.name).absolute()
  env=os.environ.copy()
  env.update(PYTHONPATH=os.pathsep.join(str(Path(p).absolute())for p in ['final','.','lab']),FS_PLUS=str(int(plus)),OPENBLAS_NUM_THREADS='1')
  self.proc=subprocess.Popen(['sim/Scripts/python.exe','-B','-u','final/'+script,str(self.root)],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',errors='replace')
 def send(self,op,**q):
  print(json.dumps(dict(op=op,**q)),file=self.proc.stdin,flush=True)
  for s in self.proc.stdout:
   if not s.startswith('@@'):continue
   r=json.loads(s[2:])
   if 'error'in r:raise RuntimeError(r['error'])
   return r
  raise RuntimeError(f'sim exited with {self.proc.poll()}')
 def frames(self):return np.load(self.root/'ob.npy')
 def close(self):
  if self.proc.poll() is None:
   self.proc.stdin.close()
   try:self.proc.wait(timeout=25)
   except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
  self.t.cleanup()
def run_episode(engine,sim,job):
 scene=job['scene'];trace=[];key=job['key'];mode=job.get('mode','write')
 sim.send('reset',scene=scene,index=job['index'],split=job['split'],case=job.get('case',0),vid=job.get('vid',False))
 start=time.time()
 for token in job['words']:
  frames=sim.frames()
  cmd,bank,z,log=engine.command(key,frames,token,mode)
  shift=[0.,0.]
  if bank is not None:
   sim.send('approach',bank=bank)
   shift,log['aim']=engine.guide(bank,z,sim.frames(),job['guide'])
  log['shift']=shift;res=sim.send('act',**cmd,shift=shift)
  log.update(res);trace.append(log)
 final=sim.send('finish')
 if job.get('vid',False):
  dest=Path('final/trials')/(job['id']+'.npz')
  np.savez_compressed(dest,v=np.load(sim.root/'replay.npy'))
 return dict(**job,trace=trace,sim=final,seconds=round(time.time()-start,2))
def develop():
 engine=Machine()
 for lp in [False,True]:
  sim=Client(lp)
  try:
   rows=[]
   pairs=[('k4',['移放','推合'])]if lp else [('cup',['近移放']),('stove',['原地旋转']),('pan',['远移放']),('cup',['近移放']),('cup',['近移放'])]
   for n,(scene,words)in enumerate(pairs):
    job=dict(id='develop_'+str(lp)+str(n),scene=scene,words=words,key='k4'if lp else 'tri',index=40,split='official'if lp else 'demo',mode='wrong'if n==4 else 'write',guide='misplaced'if n==3 else 'edited',vid=(n==0))
    row=run_episode(engine,sim,job);rows.append(row)
    print(scene,job['mode'],[x['choice']for x in row['trace']],row['sim']['steps'],row['sim']['stable'],flush=True)
    save(R/f'live_dev_{lp}.json',rows)
  finally:sim.close()
 engine.verify()
if __name__=='__main__':develop()
