"""Predeclare a separate, single-camera conditional task, preserving main arms intact."""
from registry import *
import random,sys
def build():
 v=read(P/'plus.json')+read(P/'supplement.json');rng=random.Random(408731)
 a=[]
 for group in ['background','light','view','appearance','multi','add','layout','clean']:
  ids=[r['id']for r in v if r['task']=='pot'and r['group']==group]
  rng.shuffle(ids)
  if group=='clean':ids=[0]*6
  for rank,case in enumerate(ids[:6]):
   uid=f'{group}_{rank}'
   a.append(dict(key=uid,case=case,group=group,rank=rank,tests=list(range(72100+rank*8,72108+rank*8)),
                 fit=list(range(73400+len(a)*16,73416+len(a)*16))))
 assert len(a)==48
 return a
def checkplan():
 a=build()
 if (P/'bridge_sign.json').exists():assert read(P/'bridge_sign.json')==a
 else:save(P/'bridge_sign.json',a)
 return a
def sources():
 return [Path('final')/s for s in ['plan/bridge_sign.json','plan/bridge.md','plan/lock_loop.json','plan/lock_main.json','plan/lock_d2_prediction.json','bridge_design.py','bridge_sim.py','probegrip.py','world.py','extra.py','arm.py','sitecustomize.py']]
def freeze(name,k):
 d={s.as_posix():sha(s) for s in k}
 f=P/f'lock_bridge_{name}.json'
 if f.exists():assert d==read(f)
 else:save(f,d)
 return sha(f)
if __name__=='__main__':
 a=checkplan()
 print(len(a),sum(len(r['fit'])for r in a),sum(len(r['tests'])for r in a)*2)
 if 'lock'in sys.argv:print('acquisition',freeze('cal',sources()))

