from registry import *
import random,collections
def instructions(scene):
 return {'pot':['原地旋转','近移放'],'fry':['原地旋转','远移放'],'k4':['移放','推合']}[scene]
def condition(scene,index,tag,part,case=0,vid=False):
 words=instructions(scene);key='tri'if scene!='k4'else 'k4'
 md={'off':'off','badcmd':'wrong','direct':'direct','swap':'substitute','direct_fixed':'direct'}.get(tag,'write')
 cmd=words[::-1]if tag=='reverse'else words
 guide={'direct_fixed':'fixed'}.get(tag,tag if tag in ['wrist','raw','raw08','fixed','average','misplaced','channel','shuffled','sameview','screen']else 'edited')
 name=f'{part}_{scene}_{case}_{index}_{tag}'
 return dict(id=name,scene=scene,index=index,tag=tag,key=key,words=cmd,mode=md,guide=guide,case=case,vid=vid,split='official')
def f1():
 jobs=[]
 for block,T in [('f1',['main','raw','wrist','misplaced','fixed']),('command',['off','badcmd','direct','swap','reverse','direct_fixed'])]:
  for first in range(0,50,10):
   for s in ('pot','fry'):
    for i in range(first,first+10):
     for tag in T:jobs.append(condition(s,i,tag,block,vid=(i in [0,7,19,31,42]and tag in ('main','raw','swap','reverse'))))
 return jobs
def f2():
 jobs=[];switch=random.Random(95987)
 shared=['main','raw','wrist','misplaced','fixed']
 cards=read(P/'plus.json');supp=read(P/'supplement.json')
 switch.shuffle(cards);switch.shuffle(supp)
 # One rollout for each of the selected official Plus tasks, at that task's init[0].
 for record in cards+supp:
  i=record.get('init',0);s=record['task'];k=record['id'];part='official'if k<10000 else 'supp'
  for t in shared:jobs.append(condition(s,i,t,part,k,vid=(k%27==0 and t in ('main','raw'))))
 # Matched clean for the exact legacy K4 driver. K3 clean uses ordinary LIBERO in F1.
 for s in ['k4','pot']:
  for i in range(50):
   for t in shared:jobs.append(condition(s,i,t,'clean',vid=(i in [0,7]and t=='main')))
 # Independent initial-state rotation rule on the official background/camera/light cards.
 # Do NOT count these as the official one-rollout numbers.
 repeat=[];sub=collections.defaultdict(list)
 for r in cards:
  if r['group']not in ['add','layout']:sub[r['task']].append(r)
 for s,rows in sub.items():
  for i,r in enumerate(rows):
   idx=1+i%49
   for tag in ['main','raw']:repeat.append(condition(s,idx,tag,'repeat',r['id']))
 return jobs+repeat
def declaration():
 for k,F in [('native',f1),('plus',f2)]:
  jobs=F()
  assert len({r['id']for r in jobs})==len(jobs)
  print(k,len(jobs),collections.Counter(r['id'].split('_')[0]for r in jobs))
  save(P/f'{k}_jobs.json',jobs)
def hashlist():
 root=Path('final')
 src=['machine.py','lab/guide.py','lab/compile2.py','lab/bank.py','lab/decision.py','lab/session.py','lab/mix.py','lab/motor.py','encode.py','prepare.py','extend_nsm.py','train.py','lab/models.py']
 src+=['weights/'+s for s in ['encoder.pt','project.pt','nsm.pt','nsm_extended.pt']]
 src+=['lab/memory/'+k for k in ['align_A.json','templates_A.npy','templates_A.json','refine_A.pt','guide_A.pt']]
 ks=['execute3.py','operator3.py','reconcile.py','world.py','arm.py','service.py','calibrate.py','registry.py','shield.py','sweep.py','guidance.py','wordflow.py','base.py','extra.py','design.py','families.py','single_encode.py','library.py','track.py']
 src.extend('final/'+k for k in ks)
 src.extend('final/plan/'+k for k in ['protocol.md','plus.json','supplement.json','native_jobs.json','plus_jobs.json','bench.md'])
 src.extend(k.as_posix()for k in (root/'model').iterdir()if k.name.startswith(('family','paths','probes','tri','writer','shield','ops_')))
 src.extend(k.as_posix()for k in (D/'init').glob('*.npy'))
 src.extend(k.as_posix()for k in (plus/'envs').rglob('*.py'))
 src.extend([task(native,k).as_posix()for k in ['pot','fry']])
 return {s:sha(Path(s))for s in sorted(src)}
def verify():
 lk=read(P/'lock_main.json')
 for path,value in lk.items():
  assert sha(Path(path))==value,'inference or data changed: '+path
 return sha(P/'lock_main.json')
if __name__=='__main__':
 assert not (P/'lock_main.json').exists()
 declaration()
 save(P/'lock_main.json',hashlist())
 print('locked',verify())
