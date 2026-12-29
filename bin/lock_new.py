"""Lock the new training outputs before closed-loop execution. Do not edit archive."""
import json,os,hashlib,sys
from pathlib import Path
import design
from registry import sha,P,R,read,save
root=Path(os.environ['PS'])
prev=read(Path('original_locks/lock_main.json'))
for f,v in prev.items():
 assert sha(root/f)==v,('original artifact drift',f)
locked=design.hashlist()
assert set(locked)==set(prev),(set(locked)-set(prev),set(prev)-set(locked))
diff=sorted(k for k in locked if locked[k]!=prev[k])
print('recorded file changes',diff)
expected={'lab/bank.py','lab/compile2.py','final/wordflow.py','final/world.py','final/model/writer.pt','lab/memory/refine_A.pt'}
assert set(diff)==expected, diff
for name in ('native_jobs','plus_jobs','basket_plan'):
 p=P/(name+'.json')
 assert p.read_bytes()==(root/p).read_bytes()
for f in ['draw_once.py','final/runbench.py','final/independent_check.py','final/basket_code.py','final/basket_plan.py','final/basket_live.py','final/model/basket_writer.pt','final/model/hold_cup.pt']:
 locked[f]=sha(Path(f))
manifest=dict(variant='one forward pass of a Transformer conditioned on H, role, phase',pretrained='tri and extended K4 held constant',old_lock=sha(Path('original_locks/lock_main.json')),changed=diff,old={k:prev[k] for k in diff},new={k:locked[k] for k in diff})
for path,contents in [(P/'lock_main.json',locked),(P/'rerun.json',manifest)]:
 if path.exists(): assert read(path)==contents
 else:save(path,contents)
print('new lock',design.verify())
from basket_plan import locked as lock_basket
print('basket',lock_basket())
for f in ['native','plus']:
 jobs=read(P/(f+'_jobs.json'))
 assert len(set(j['id'] for j in jobs))==len(jobs)
 print('plan',f,len(jobs))
