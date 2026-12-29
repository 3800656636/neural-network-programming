"""Frozen DROID wrist model guarding a LIBERO procedure. All replacements precede round 5."""
from u_cards import *
from execute3 import Machine,Client
from operator3 import imagehash
from u_read import torch,np,loadu,real_model,batch_pred,predict,exchange,write4,bit,separate,project,batch,digest
from real_bind import evaluate
from paired import lines
import datetime,time,traceback
def calibrate():
 lock()
 if not UOBS.exists():
  cl=Client(True,'u_env.py')
  try:
   cl.send('adapt',key='up_clean')
   x=cl.frames();assert x.shape==(32,2,8,128,128,3)
   tmp=UOBS.with_suffix('.temp.npz');np.savez_compressed(tmp,examples=x);tmp.replace(UOBS)
  finally:cl.close()
 print('anonymous calibration',sha(UOBS),flush=True)
class DROID:
 def __init__(self):
  self.machine=Machine(('tri',))
  self.u=loadu();self.c=real_model();self.ur=read(M/'u_rule.json')
  self.cr=read(M/'cbind_wrist.json')
  self.anchor=torch.load(M/'u_reference.pt',map_location='cuda',weights_only=True)
  self.verify()
  self.rule=self.ur['rise'];self.j=self.rule['at'][0]
  with np.load(UOBS)as f:cal=f['examples']
  self.identify(cal)
 def verify(self):
  self.machine.verify()
  assert digest(self.u)==self.ur['sha']==self.anchor['sha'] and digest(self.c)==self.cr['sha']
 def encode(self,observations):
  parts=observations.reshape(-1,2,128,128,3)
  v=torch.cat([project(batch(self.machine.net,parts[i:i+12]),self.machine.pca).half().float()for i in range(0,len(parts),12)])
  return v.reshape(-1,4,144,128)
 @torch.inference_mode()
 def identify(self,observations):
  z=self.encode(observations).reshape(len(observations),2,4,144,128)
  x= z[:,:,[0,2,3]]
  states,opened=[batch_pred(self.u,x[:,i])[2]for i in [0,1]]
  v=states[:,3,self.j]
  y,sil,pc=separate(v[:,None]);q=torch.as_tensor(y,device=v.device).bool()
  change=(states[:,:4]-opened[:,:4]).square().mean((1,2)).sqrt()
  if change[q].median()<change[~q].median():q=~q
  self.plus=v[q].mean();self.minus=v[~q].mean()
  self.details=dict(n=len(v),pos=int(q.sum()),low=float(self.minus),high=float(self.plus),change=[float(change[k].median())for k in (~q,q)],same_direction=bool((self.plus-self.minus)*self.rule['sign']>0),sil=sil)
  print('mapping',self.details,flush=True)
 @torch.inference_mode()
 def infer(self,v):
  z=self.encode(v)
  x=z[:,[0,2,3]];r=self.rule;j=self.j
  p,s,b=predict(self.u,x)
  scores=dict(raw=bit(b[:,-1],r),unsup=bit(b[:,-1],self.ur['unsup']))
  _,_,cg,_=evaluate(self.c,z[:,1:])
  scores['C']=bit(cg[:,-1],self.cr['gate'])
  delta={}
  for tag in ['swap','remote','same','mean']:
   w,s1,g=predict(self.u,x,exchange(b,r,tag))
   scores[tag]=bit(g[:,-1],r)
   delta[tag]=dict(visual=float((p-w).norm()),rise_mm=float((s1[0,2]-s[0,2])*130.))
  distance=self.plus-self.minus
  assert abs(float(distance))>1.e-8
  t=((2*b[:,3,j]-self.plus-self.minus)/distance).clamp(-1.4,1.4)
  scores['threshold']=t
  lo,hi=r['donors'];recode=(lo+hi)*.5+t*(hi-lo)*.5
  for tag in ('mapped','wrong','exposed'):
   fresh=tag=='exposed';src=x if fresh else self.anchor['x']
   mem=b[:,3]if fresh else self.anchor['b'][None]
   addr=(j+7)%16 if tag=='wrong'else j
   v=mem[:,addr]+(recode-mem[:,j])
   _,_,g=predict(self.u,src,write4(addr,v))
   scores[tag]=bit(g[:,-1],r)
  assert set(scores)==set(SC)
  return {t:float(k.item())for t,k in scores.items()},delta
def episode(r,brain,sim):
 mode=r['mode'];log=[];decision=None;first=None;effect={};retry=deliver=False
 video=mode=='raw'and r['seed']%10==0
 sim.send('reset',key=r['key'],seed=r['seed'],stress=r['stress'],vid=video)
 def cmd(word,target):
  rec=brain.machine.command('tri',sim.frames(),word)[-1]
  log.append(rec);return rec['choice']==target
 if cmd('原地旋转',2):
  sim.send('rotate')
  if cmd('近移放',0):
   sim.send('lift')
   frames=sim.frames();first=imagehash(frames)
   decision,effect=brain.infer(frames)
   if mode=='raw':
    folder=D/'u_frames';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/(r['id']+'.npz'),frames=frames)
   retry=decision['raw']>0 if mode=='opposite'else decision[mode]<=0
   if retry:
    sim.send('release_return')
    if cmd('近移放',0):sim.send('lift');deliver=True
   else:deliver=True
 end=sim.send('end_trial',deliver=deliver)
 if video:np.savez_compressed(Path('final/trials')/(r['id']+'.npz'),v=np.load(sim.root/'replay.npy'))
 return dict(**r,trace=log,decision_frame=first,gate=decision,effect=effect,retry=retry,deliver=deliver,sim=end)
def run():
 key=lock_exec();path=R/'u_live.jsonl'
 done=lines(path);seen={q['id']for q in done}
 assert len(seen)==len(done)and all(r['lock']==key for r in done)
 todo=[r for r in jobs()if r['id']not in seen]
 if not todo:return
 print('remaining',len(todo),flush=True)
 actor=DROID();save(R/'u_live_fit.json',actor.details)
 cl=None;prev=None;ts=time.time()
 try:
  for i,r in enumerate(todo):
   if r['key']!=prev:
    if cl is not None:cl.close();cl=None
    actor.verify();prev=r['key']
   for attempt in range(2):
    try:
     if cl is None:cl=Client(True,'u_env.py')
     v=episode(r,actor,cl)
     break
    except Exception:
     with (R/'u_live_infra.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(dict(id=r['id'],reason=traceback.format_exc()))+'\n')
     if cl is not None:cl.close();cl=None
     if attempt:raise
   v.update(lock=key,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
   with path.open('a',encoding='utf8')as f:f.write(json.dumps(v,allow_nan=False,ensure_ascii=False)+'\n')
   if i%8==0 or i==len(todo)-1:print(i+1,len(todo),v['id'],v['sim']['ordered'],round(time.time()-ts,1),flush=True)
 finally:
  if cl is not None:cl.close()
  actor.verify()
if __name__=='__main__':
 calibrate()
 if 'run'in sys.argv:run()
