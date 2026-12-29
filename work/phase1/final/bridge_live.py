"""Second controlled test. The actor sees only the world model inputs and a 16-trial anonymous support set."""
import os,sys,time,numpy as np,datetime,traceback,torch,json
from execute3 import Client,Machine
from guide import embed
from operator3 import imagehash
from bridge_core import build_target,getsource,query
from bridge_design import *
from real_bind import real_model
from base import digest
from paired import lines
A=D/'adapt'
def locked():
 for name in ('cal',):
  for path,val in read(P/f'lock_bridge_{name}.json').items():assert sha(Path(path))==val,path
 files=sources()+[Path('final')/s for s in ['bridge_core.py','bridge_acquire.py','bridge_live.py','operator3.py','execute3.py','holding.py','families.py','real_bind.py','model/bridge_tri.pt','model/bridge_C.pt','model/cbind_cup.json','plan/bridge_exec.md']]
 files.extend([Path('lab/memory/C.pt')]+[A/(r['key']+'.npz')for r in checkplan()])
 lock=freeze('run',files)
 print('lock',lock,flush=True);return lock
class ProtectedDecision:
 def __init__(self):
  self.machine=Machine(('tri',))
  self.models=dict(tri=self.machine.ms['tri'],C=real_model())
  self.src={k:getsource(m,k)for k,m in self.models.items()}
  self.maps={}
 def verify(self):
  for k,m in self.models.items():assert digest(m)==self.src[k]['sha']
  self.machine.verify()
 @torch.inference_mode()
 def read(self,v):
  return embed(self.machine.net,self.machine.pca,v)
 @torch.inference_mode()
 def adapt(self,frames):
  z=self.read(frames).reshape(len(frames),2,3,144,128)
  self.maps={k:build_target(m,z[:,0],z[:,1],k)for k,m in self.models.items()}
  return {k:{p:item[p]['stats']for p in ['map','visual']}for k,item in self.maps.items()}
 def infer_command(self,v,word):
  return self.machine.command('tri',v,word)[-1]
 @torch.inference_mode()
 def predicate(self,v):
  z=self.read(v);vals={}
  for key,m in self.models.items():
   t=query(m,z,self.src[key],self.maps[key],key)
   vals[key]={k:y[0]for k,y in t.items()}
  return vals
def trial(sim,actor,item,seed,stress,mode,pilot=False):
 video=(seed in item['tests'][:1]and mode!='remote')
 task=f"switch_{item['key']}_{seed}_{stress}_{mode}"
 t0=time.time()
 sim.send('demo'if pilot else 'reset',key=item['key'],seed=seed,stress=stress,vid=video)
 trace=[];gate=None;retry=deliver=False;hash1=None
 def issue(word,k):
  log=actor.infer_command(sim.frames(),word);trace.append(log);return log['choice']==k
 if issue('原地旋转',2):
  sim.send('rotate')
  if issue('近移放',0):
   sim.send('lift')
   v=sim.frames();gate=actor.predicate(v);hash1=imagehash(v)
   if not pilot and mode=='protected':
    z=D/'bridge_frames';z.mkdir(exist_ok=True)
    np.savez_compressed(z/(task+'.npz'),v=v)
   go=gate['tri']['remote'if mode=='remote'else 'protected']>0
   if mode=='opposite':go=not go
   if not go:
    retry=True;sim.send('release_return')
    if issue('近移放',0):sim.send('lift');deliver=True
   else:deliver=True
 v=sim.send('end_trial',deliver=deliver)
 if video:
  np.savez_compressed(Path('final/trials')/(task+'.npz'),v=np.load(sim.root/'replay.npy'))
 return dict(id=task,key=item['key'],case=item['case'],group=item['group'],rank=item['rank'],seed=seed,stress=stress,mode=mode,trace=trace,
       gate=gate,decision_frame=hash1,deliver=deliver,retry=retry,sim=v,seconds=time.time()-t0)
def jobs(x):
 for i in x['tests']:
  for z in [0,1]:
   for m in ['protected','opposite']+(['remote']if i==x['tests'][0]else []):
    yield f"switch_{x['key']}_{i}_{z}_{m}",i,z,m
def run(pilot=False,start=0,stride=1):
 cards=checkplan();path=R/'bridge_live.jsonl'
 if pilot:
  cards=[dict(cards[-1],tests=[77900])];path=R/'bridge_demo.jsonl';lock='demo'
 else:lock=locked()
 old=lines(path);done={d['id']for d in old};assert len(old)==len(done)
 assert all(x['lock']==lock for x in old)
 print('already',len(old),flush=True)
 actor=ProtectedDecision()
 sim=None;t0=time.time();errors=[]
 try:
  for i,x in enumerate(cards):
   if i%stride!=start:continue
   todo=[v for v in jobs(x)if v[0]not in done]
   if not todo:continue
   if i%5==0 and sim is not None:sim.close();sim=None
   f=A/(x['key']+'.npz')
   if pilot and not f.exists():
    if sim is None:sim=Client(True,'bridge_sim.py')
    sim.send('adapt',key=x['key']);obs=sim.frames()
   else:
    with np.load(f)as a:obs=a['obs']
   training=actor.adapt(obs)
   actor.verify()
   print(i,x['key'],x['case'],training['tri']['map'],'left',len(todo),flush=True)
   for step,(uid,seed,s,mode)in enumerate(todo):
    for attempt in range(2):
     try:
      if sim is None:sim=Client(True,'bridge_sim.py')
      a=trial(sim,actor,x,seed,s,mode,pilot)
      assert a['id']==uid
      a.update(lock=lock,cal=training,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
      with path.open('a',encoding='utf8')as stream:stream.write(json.dumps(a,ensure_ascii=False,allow_nan=False)+'\n')
      if pilot or (step+1)%8==0 or step==len(todo)-1:
       print(uid,a['sim']['ordered'],a['retry'],a['sim']['steps'],round(time.time()-t0,1),flush=True)
      break
     except Exception as err:
      with (R/'bridge_errors.jsonl').open('a',encoding='utf8')as fo:fo.write(json.dumps(dict(uid=uid,attempt=attempt,trace=traceback.format_exc()))+'\n')
      print('execution error',uid,str(err)[-300:],flush=True)
      if sim is not None:sim.close();sim=None
      if attempt:errors.append(uid)
    if len(errors)>2:raise RuntimeError(errors)
 finally:
  if sim is not None:sim.close()
  actor.verify()
 print('finished',len(cards),'infra',errors,flush=True)
if __name__=='__main__':run('pilot'in sys.argv)

