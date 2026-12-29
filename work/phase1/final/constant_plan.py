"""Hold out perturbation configurations from the other two supplemental protocols."""
from registry import *
from lock_d2 import seal
import sys,random
CDF=D/'constant';CDF.mkdir(exist_ok=True)
def configs():
 old=read(P/'bridge_sign.json')+read(P/'field_plan.json')['cards']
 skip={q['case'] for q in old}
 ls=read(P/'plus.json')+read(P/'supplement.json')
 rng=random.Random(598244);a=[]
 for g in ['clean','background','light','view','appearance','multi','add','layout']:
  ids=sorted(q['id']for q in ls if q['id']not in skip and q['group']==g and q['task']=='pot')
  for rank,c in enumerate(rng.sample(ids,4)if g!='clean'else [0]*4):
   a.append(dict(key=f'program_{g}_{rank}',group=g,case=c,rank=rank,tests=list(range(87500+8*rank,87508+8*rank)),
                 fit=list(range(88000+len(a)*16,88016+len(a)*16))))
 assert len(a)==32
 p=P/'constant.json'
 if p.exists():assert read(p)==a
 else:save(p,a)
 return a
def jobs():
 for cfg in configs():
  for seed in cfg['tests']:
   for mode in ('edit','raw','remote','center','fixed'):
    yield dict(id=f"change_{cfg['key']}_{seed}_{mode}",mode=mode,seed=seed,group=cfg['group'],rank=cfg['rank'],key=cfg['key'],case=cfg['case'])
def lock():
 for k,v in read(P/'lock_main.json').items():assert sha(Path(k))==v,k
 config=configs()
 files=[Path('final')/x for x in ['sitecustomize.py','constant_plan.py','constant_env.py','constant_live.py','constant_core.py','bridge_sim.py','world.py','arm.py','calibrate.py','operator3.py','execute3.py','extra.py','reconcile.py','shield.py','plan/constant.md','plan/constant.json','plan/bridge_sign.json','plan/field_plan.json','plan/lock_main.json']]
 seal('constant_method',files)
def run_lock():
 lock()
 files=[P/'lock_constant_method.json',M/'constant.pt',R/'constant_calibration.json']+[CDF/(v['key']+'.npz')for v in configs()]
 seal('constant_trial',files);return sha(P/'lock_constant_trial.json')
if __name__=='__main__':
 print(len(list(jobs())),[c['case']for c in configs()])
 if 'lock'in sys.argv:lock()
