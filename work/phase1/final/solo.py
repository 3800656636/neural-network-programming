from arm import *
from world import Trial
from calibrate import targets,center,look
from motor import execute
from time import time
import sys
def test(t,tag,ids,modes,cfg=None):
 z=read(R/(f'{t}_reconcile.json' if tag=='hover' else f'{t}_blind.json'))
 e=Trial(t);start=time();dest=R/f'dev_{tag}_{t}.json';rows=[]
 try:
  for j,i in enumerate(ids):
   for mode in modes:
    F=z['raw'];a=np.array(F[i])
    if mode=='plain':shift=np.zeros(2)
    elif mode in ['edited','teacher']:shift=np.array(z[mode][i])
    elif mode=='blend':shift=.5*np.array(z['relative'][i])+.5*np.array(z['wrist'][i])
    else:shift=.8*np.array(z[mode][i])
    shift=np.clip(shift,-.026,.026)
    e.reset(i,'fresh')
    for _ in range(10):e.step(np.r_[np.zeros(6),-1])
    if t=='bowl':
     if tag=='hover':
      a=Arm(e.obs,e.step);center(a,t);look(e)
     pol=next(x for x in read(Path('lab/memory/templates_A.json'))if x['toggle'])
     r=execute(e.obs,e.step,pol,shift,{})
     width=r['width']
    else:
     a=Arm(e.obs,e.step)
     if tag=='hover':
      center(a,t);look(e)
      a.plan(targets[t],shift);a.move(7);a.move(8);a.move(9,v=.005);a.move(10,v=.004,hold=4)
      a.lift();a.finish()
     else:a.execute(targets[t],shift,cfg)
     width=next(p[-1]for k,n,p in a.poses if k==15)
    for _ in range(10):e.step(np.r_[np.zeros(6),-1])
    rec=dict(mode=mode,shift=shift.tolist(),id=int(i),width=float(width),**e.score())
    rows.append(rec);save(dest,rows)
   if j%4==0 or j==len(ids)-1:print(t,j+1,{mode:sum(r['stable']for r in rows if r['mode']==mode)for mode in modes},round(time()-start,2),flush=True)
 finally:e.close()
if __name__=='__main__':
 for t in sys.argv[1:]:test(t,'guide',range(24),['raw','blend','plain'])
