from registry import *
from lock_d2 import seal
import random,sys
UOBS=D/'u_fit_rgb.npz'
def cards():
 exclude={r['case']for r in read(P/'bridge_sign.json')+read(P/'field_plan.json')['cards']+read(P/'constant.json')}
 st=read(P/'plus.json')+read(P/'supplement.json')
 rng=random.Random(47352);v=[]
 for i,g in enumerate(['clean','background','view','light','add','layout','appearance','multi']):
  ids=sorted(q['id']for q in st if q['id']not in exclude and q['task']=='pot' and q['group']==g)
  case=0 if g=='clean'else rng.choice(ids)
  v.append(dict(key='up_'+g,group=g,case=case,fit=list(range(92000,92032)),tests=list(range(92100+i*10,92110+i*10))))
 f=P/'u_cards.json'
 if f.exists():assert read(f)==v
 else:save(f,v)
 return v
def jobs():
 for v in cards():
  for i in v['tests']:
   for j in [0,1]:
    for mode in ['raw','opposite']+(['swap','remote','mapped','C']if i==v['tests'][0]else []):
     yield dict(id=f"droidU_{v['key']}_{i}_{j}_{mode}",seed=i,stress=j,key=v['key'],case=v['case'],group=v['group'],mode=mode)
SC=('raw','swap','same','remote','mean','unsup','C','mapped','wrong','threshold','exposed')
def lock():
 cards()
 s=[Path('final')/x for x in ['sitecustomize.py','u_cards.py','u_live.py','u_env.py','u_read.py','u_net.py','world.py','arm.py','bridge_sim.py','probegrip.py','extra.py','field_env.py','operator3.py','execute3.py','plan/u_live.md','plan/u_cards.json','plan/lock_main.json','plan/lock_u_method.json','plan/lock_d2_prediction.json']]
 seal('u_design',s)
def lock_exec():
 lock()
 for name in ['main','u_method','u_prediction','d2_prediction']:
  for k,v in read(P/f'lock_{name}.json').items():assert sha(Path(k))==v,k
 seal('u_exec',[P/'lock_u_design.json',P/'lock_u_prediction.json',UOBS])
 return sha(P/'lock_u_exec.json')
if __name__=='__main__':
 print(len(list(jobs())),[(q['key'],q['case'])for q in cards()])
 if 'lock'in sys.argv:lock()
