"""Prospective test of a real wrist-camera world model as a LIBERO program predicate."""
import sys,os,datetime,time,json,traceback
from field_cards import *
from execute3 import Machine,Client
from operator3 import imagehash
import torch,numpy as np
from guide import embed
from bridge_core import calibration,locate,novelty
from wrist_select import query,record,loadw,srcw,rules,Program,bit,digest
from paired import lines
from lock_d2 import seal
F=D/'field_fit.npz'
def seal_input():
 files=sources()+[Path('final')/q for q in ['field_live.py','field_cards.py','field_env.py','plan/field.md','plan/field_plan.json','plan/lock_w_method.json','plan/lock_wc_method.json','bridge_core.py','execute3.py','operator3.py','wrist_read.py','wrist_select.py']]
 seal('field_design',files)
def locked():
 seal_input()
 files=[P/'lock_field_design.json',P/'lock_wc_prediction.json',P/'lock_w_prediction.json',F,M/'wrist.pt',M/'wrist_causal.pt',M/'wrist_rules.pt']
 for n in ['main','wc_method','w_method','wc_prediction','w_prediction']:
  for k,v in read(P/f'lock_{n}.json').items():assert sha(Path(k))==v,k
 seal('field_run',files)
 return sha(P/'lock_field_run.json')
def collect():
 if not F.exists():
  client=Client(True,'field_env.py')
  try:
   client.send('adapt',key='real_clean')
   v=client.frames()
   assert v.shape==(16,2,6,128,128,3)
   np.savez_compressed(F,obs=v)
  finally:client.close()
 print('anonymous wrist anchors',sha(F))
class Agent:
 def __init__(self):
  self.actor=Machine(('tri',))
  self.m=loadw();self.src=srcw(self.m);self.auto=rules(self.m)['auto']['gate']
  with np.load(F)as fit:self.calibrate(fit['obs'])
 def check(self):
  assert self.src['sha']==digest(self.m)
  self.actor.verify()
 def observe(self,v):return embed(self.actor.net,self.actor.pca,v)
 @torch.inference_mode()
 def calibrate(self,rgb):
  z=self.observe(rgb).reshape(len(rgb),2,3,144,128)
  a,b=[record(self.m,z[:,i])[1]for i in [0,1]]
  self.map,_=calibration(a[:,3],novelty(a,b))
  self.vis,_=calibration(z[:,0,-1],(z[:,0]-z[:,1]).square().mean((1,2,3)).sqrt())
  print('calibration',self.map['stats'],self.vis['stats'],flush=True)
 @torch.inference_mode()
 def scores(self,v):
  z=self.observe(v)
  assert z.shape==(1,3,144,128)
  _,h,g,_=query(self.m,z)
  src=self.src;t=src['rule'];j=src['site']
  pitch=locate(h[:,3],self.map).clamp(-1.4,1.4)
  base=src['anchor']
  val=dict(raw=bit(g[:,-1],t),auto=bit(g[:,-1],self.auto),direct=pitch,visual=locate(z[:,-1],self.vis))
  for mode in ['protected','remote','reverse','exposed','rotate','intercept','swap','same','swap_remote']:
   u=-pitch if mode=='reverse'else pitch*0 if mode=='intercept'else pitch
   if mode in ('swap','same','swap_remote'):u=torch.where(val['raw']>0,1.,-1.)*(1 if mode=='same'else -1)
   raw=mode in ('exposed','swap','same','swap_remote')
   ref=z if raw else base
   post=src['mid']+src['diff']*u[:,None]
   d=post-(h[:,3,j]if raw else src['pre'])
   if mode=='rotate':d=d.roll(79,1)
   addr=(j+53)%144 if 'remote'in mode else j
   adr=torch.tensor([[432+addr]],device=z.device)
   prog=Program(adr,d[:,None],d.new_ones(1,1))
   _,_,f,_=query(self.m,ref,program=prog)
   val[mode]=bit(f[:,-1],t)
  return {k:float(x.item())for k,x in val.items()}
def episode(row,actor,sim):
 data=row.copy();mode=row['mode'];t0=time.time()
 video=row['seed']%8==85500%8
 sim.send('reset',key=row['key'],seed=row['seed'],stress=row['stress'],vid=video)
 trace=[];gate=None;retry=False;deliver=False;frame=None
 def call(word,intended):
  entry=actor.actor.command('tri',sim.frames(),word)[-1];trace.append(entry);return entry['choice']==intended
 if call('原地旋转',2):
  sim.send('rotate')
  if call('近移放',0):
   sim.send('lift')
   v=sim.frames();frame=imagehash(v);gate=actor.scores(v)
   if mode=='protected':
    folder=D/'field_frames';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/(row['id']+'.npz'),v=v)
   retry=(gate['protected']>0 if mode=='opposite'else gate[mode]<=0)
   if retry:
    sim.send('release_return')
    if call('近移放',0):sim.send('lift');deliver=True
   else:deliver=True
 res=sim.send('end_trial',deliver=deliver)
 if video:np.savez_compressed(Path('final/trials')/(row['id']+'.npz'),v=np.load(sim.root/'replay.npy'))
 data.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),trace=trace,decision_frame=frame,gate=gate,retry=retry,deliver=deliver,sim=res,seconds=time.time()-t0)
 return data
def run():
 lock=locked()
 f=R/'field_live.jsonl';past=lines(f);seen={v['id']for v in past}
 assert len(past)==len(seen)and all(r['lock']==lock for r in past)
 todo=[r for r in runs()if r['id']not in seen];begin=time.time()
 print('remaining',len(todo),flush=True)
 if not todo:return
 actor=Agent();client=None;last=None
 try:
  for i,row in enumerate(todo):
   if last!=row['key']:
    if client is not None:client.close();client=None
    last=row['key'];actor.check()
   for j in range(2):
    try:
     if client is None:client=Client(True,'field_env.py')
     r=episode(row,actor,client);r['lock']=lock
     with f.open('a',encoding='utf8')as file:file.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
     if i%8==0 or i==len(todo)-1:print(i+1,len(todo),r['id'],r['sim']['ordered'],round(time.time()-begin,1),flush=True)
     break
    except Exception:
     with (R/'field_failures.jsonl').open('a',encoding='utf8')as stream:stream.write(json.dumps(dict(job=row,trace=traceback.format_exc()))+'\n')
     if client is not None:client.close();client=None
     if j:raise
 finally:
  if client is not None:client.close()
  actor.check()
if __name__=='__main__':
 seal_input()
 if 'calibrate'in sys.argv:collect()
 if 'run'in sys.argv:run()

