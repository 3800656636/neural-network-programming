"""Time a fixed two-case infrastructure trial only. Never include in performance scores."""
from execute3 import Machine,Client,run_episode
from design import verify,read,P,save,R
import sys,time,statistics
pool=sys.argv[1]
assert pool in ('native','plus')
jobs=read(P/(pool+'_jobs.json'))
scenes=('pot','k4')if pool=='plus'else ('pot','fry')
lock=verify()
engine=Machine(('tri','k4')if pool=='plus'else ('tri',))
sim=Client(pool=='plus')
measured=[]
try:
 for scene in scenes:
  for tag in ('main','raw'):
   x=next(j for j in jobs if j['scene']==scene and j['tag']==tag)
   start=time.time()
   y=run_episode(engine,sim,dict(x,vid=False))
   measured.append(dict(scene=scene,variant=tag,seconds=time.time()-start,steps=y['sim']['steps'],first=y['trace'][0]['frame'],state=y['sim']['initsha']))
   print(measured[-1],flush=True)
  assert measured[-1]['first']==measured[-2]['first'] and measured[-1]['state']==measured[-2]['state']
finally:sim.close()
engine.verify()
save(R/f'pilot_{pool}.json',dict(lock=lock,cases=measured,median=statistics.median(q['seconds']for q in measured)))
