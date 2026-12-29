"""No policy, no task decisions. Check clean K4 and non-evaluation renderer settings."""
from world import *
from extra import metadata
assert lp
key='k4';key0=task(lib,key);names={q.get('name')for q in plus_meta.values()}
def unused(q):
 return next(t.stem for t in key0.parent.glob(key0.stem+'_'+q+'*.bddl') if t.stem not in names and 'copy'not in t.name and t.stem[-1].isdigit())
plus_meta[9001]=dict(name=unused('table_'),task=key,group='background')
plus_meta[9002]=dict(name=unused('light_'),bddl=str(key0.parent/(unused('light_')+'.bddl')),task=key,group='light')
plus_meta[9003]=dict(name=key0.stem+'_view_12_1_104_0_0_initstate_0',task=key,group='view')
assert plus_meta[9003]['name'] not in names
plus_meta[20001]=dict(task=key,group='appearance',material=2)
plus_meta[20002]=dict(task=key,group='multi',view=9003,background=9001,light=9002,material=9)
for cid in [0,9001,9002,9003,20001,20002]:
 print('loading',cid,flush=True)
 e=Trial(key,cid)
 try:
  e.reset(0);pic=e.rgb();q=metadata(e)
  print('renderer',cid,q['camera'][:3],q['light'][:1],pic.mean(),hashlib.sha256(pic.tobytes()).hexdigest()[:10],flush=True)
 finally:e.close()
