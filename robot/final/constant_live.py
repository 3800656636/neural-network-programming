from constant_core import *
from execute3 import Client
from paired import lines
import datetime,time,traceback
def collect():
 lock();started=time.time();client=None
 try:
  for i,c in enumerate(configs()):
   path=CDF/(c['key']+'.npz')
   if path.exists():
    with np.load(path)as f:assert f['images'].shape==(16,6,128,128,3)
    continue
   if client is not None and i%4==0:client.close();client=None
   for attempt in range(2):
    try:
     if client is None:client=Client(True,'constant_env.py')
     client.send('cal',key=c['key']);batch=client.frames()
     assert batch.shape==(16,6,128,128,3)
     temp=path.with_suffix('.temp.npz');np.savez_compressed(temp,images=batch);temp.replace(path)
     print(i,c['key'],sha(path)[:8],round(time.time()-started,1),flush=True)
     break
    except Exception:
     if client is not None:client.close();client=None
     if attempt:raise
 finally:
  if client is not None:client.close()
def episode(sim,machine,job,prog):
 trace=[];evidence=None;delta=None
 video=job['seed']%8==87500%8 and job['mode']in ('edit','raw')
 sim.send('reset',key=job['key'],seed=job['seed'],video=video)
 for j,word in enumerate(['原地旋转','近移放']):
  cmd,bank,z,log=machine.command('tri',sim.frames(),word)
  trace.append(log)
  if log['choice']!=[2,0][j]:break
  if j==0:sim.send('turn')
  else:
   assert bank=='cup'
   delta,evidence=solve(machine.repairs['cup'],z,prog,job['mode'])
   sim.send('carry',offset=delta)
 result=sim.send('end')
 if video:np.savez_compressed(Path('final/trials')/(job['id']+'.npz'),v=np.load(sim.root/'replay.npy'))
 return dict(**job,trace=trace,diagnostics=evidence,action=delta,sim=result)
def trial():
 key=run_lock()
 path=R/'constant.jsonl'
 recorded=lines(path);seen={r['id']for r in recorded}
 assert len(seen)==len(recorded)and all(r['lock']==key for r in recorded)
 todo=[job for job in jobs()if job['id']not in seen]
 print('remaining',len(todo),flush=True)
 if not todo:return
 m=Machine(('tri',));src=torch.load(M/'constant.pt',weights_only=True,map_location='cuda')
 assert src['tri']==digest(m.ms['tri']);sim=None;prev=None;start=time.time()
 try:
  for i,job in enumerate(todo):
   if prev!=job['key']:
    m.verify()
    if sim is not None and job['group']in ('add','layout','multi'):sim.close();sim=None
    prev=job['key']
   for attempt in range(2):
    try:
     if sim is None:sim=Client(True,'constant_env.py')
     v=episode(sim,m,job,src['programs'][job['key']])
     v.update(lock=key,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
     break
    except Exception:
     with (R/'constant_infra.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(dict(id=job['id'],error=traceback.format_exc()))+'\n')
     if sim is not None:sim.close();sim=None
     if attempt:raise
   with path.open('a',encoding='utf8')as f:f.write(json.dumps(v,allow_nan=False,ensure_ascii=False)+'\n')
   if i%10==0 or i==len(todo)-1:print(i+1,len(todo),v['id'],v['sim']['ordered'],round(time.time()-start,1),flush=True)
 finally:
  if sim is not None:sim.close()
  m.verify()
if __name__=='__main__':
 for s in sys.argv[1:]:
  if s=='collect':collect()
  elif s=='fit':
   if not (P/'lock_constant_trial.json').exists():fit()
  elif s=='trial':trial()
  else:raise ValueError(s)
