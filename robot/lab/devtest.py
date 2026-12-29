"""Separate single-skill calibration only; no composed rollout here."""
from arena import Arena
from motor import *
import sys,time
def evaluate(name,entries,view=0):
 task='bowl' if entries[0][1]==0 else 'close'
 # In both environments both predicates are logged only for final diagnosis.
 e=Arena(task);p=read(M/'templates_A.json');out=[];now=time.time()
 try:
  for j,(i,k,shift,config)in enumerate(entries):
   e.reset(i,'dev',view=view)
   for r in range(10):e.step(np.array([0,0,0,0,0,0,-1]))
   log=execute(e.obs,e.step,p[k],shift,config)
   row=dict(i=i,k=k,shift=shift,config=config,report=e.report(),motion=log);out.append(row)
   (L/'record'/f'dev_{name}.json').write_text(json.dumps(out,default=lambda y:y.tolist()))
   print(j,i,shift,e.report()['last'],'ever',e.report()['ever'],'width',round(log['width'],4),'length',log['length'],'s',round(time.time()-now,2),flush=True)
 finally:e.close()
if __name__=='__main__':
 k=int(sys.argv[1])
 evaluate('base'+str(k),[(i,k,None,{})for i in range(k*5,k*5+5)])

