"""Actual conservative grip motions. Simulation truth only comes out after both instructions."""
from basket_plan import *
from basket_policy import Actor,fitguide,library
from execute3 import Client
from paired import lines
import numpy as np,time,traceback,datetime,json
def calibrate():
 assert not (P/'lock_basket.json').exists()
 if not (M/'basket_templates.json').exists():library()
 if not (M/'basket_params.json').exists():save(M/'basket_params.json',{})
 for key in BK:
  dest=BD/(key+'_approach.npz')
  if dest.exists():continue
  client=Client(False,'basket_env.py')
  try:
   client.send('cal',key=key);x=client.frames()
   assert x.shape==(45,2,128,128,3)
   tmp=dest.with_suffix('.tmp.npz')
   np.savez_compressed(tmp,rgb=x);tmp.replace(dest)
   print('calibration',key,sha(dest)[:12],flush=True)
  finally:client.close()
def test_one(client,actor,row,params,stage=0):
 trace=[]
 client.send('reset',key=row['key'],index=row['index'],fresh=row['stage']=='order',video=row['video'])
 for step,word in enumerate(row['tokens']):
  history=client.frames()
  record=actor.opcode(history,word,row['mode']);trace.append(record)
  choice=record['choice']
  if choice>=4:break
  client.send('near',command=choice)
  target=actor.offset(choice,client.frames());record['approach']=target
  client.send('carry',shift=target['offset'],stage=step+stage,parameters=params)
 result=client.send('end')
 if row['video']:np.savez_compressed(Path('final/trials')/('basket_'+row['id']+'.npz'),v=np.load(client.root/'replay.npy'))
 return dict(**row,trace=trace,sim=result)
def dev(label='dev',only=None):
 assert not (P/'lock_basket.json').exists()
 actor=Actor(False)
 params=read(M/'basket_params.json')
 out=R/('basket_'+label+'.jsonl')
 assert re.fullmatch('dev[a-z0-9_]*',label)
 old=lines(out);seen={q['id']for q in old}
 assert all(q['params']==params and q['env']==sha(Path('final/basket_env.py'))for q in old)
 for j,key in enumerate(BK):
  if only and key not in only:continue
  cl=Client(False,'basket_env.py')
  try:
   for i in range(40,45):
    for slot in [0,1]:
     r=dict(id=f'{label}_{key}_{i}_{slot}',stage='dev',key=key,index=i,tokens=[WPLAN[j]],mode='direct',video=i==40)
     if r['id']in seen:continue
     v=test_one(cl,actor,r,params,slot)
     v.update(params=params,env=sha(Path('final/basket_env.py')),slot=slot)
     with out.open('a',encoding='utf8')as f:f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
     g=v['sim']['grasp'][0]
     print(v['id'],v['sim']['stable'],v['sim']['steps'],np.round([g['width'],g['rise'],g['arrival']],3),v['sim']['first'],flush=True)
  finally:cl.close()
 actor.verify()
def trial():
 lock=locked();out=R/'basket.jsonl'
 past=lines(out);seen={q['id']for q in past};assert len(seen)==len(past) and all(v['lock']==lock for v in past)
 todo=[j for j in jobs()if j['id']not in seen]
 print('remaining',len(todo),flush=True)
 if not todo:return
 actor=Actor();parameters=read(M/'basket_params.json');cl=None;last=None;start=time.time()
 try:
  for i,q in enumerate(todo):
   if q['stage']!=last:
    if cl is not None:cl.close();cl=None
    actor.verify();last=q['stage']
   for attempt in range(2):
    try:
     if cl is None:cl=Client(False,'basket_env.py')
     v=test_one(cl,actor,q,parameters)
     break
    except Exception:
     with (R/'basket_infra.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(dict(job=q,error=traceback.format_exc()))+'\n')
     if cl is not None:cl.close();cl=None
     if attempt:raise
   v.update(lock=lock,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
   with out.open('a',encoding='utf8')as f:f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
   if i%8==0 or i+1==len(todo):print(i+1,len(todo),v['id'],v['sim']['all_first'],round(time.time()-start,1),flush=True)
 finally:
  if cl is not None:cl.close()
  actor.verify()
if __name__=='__main__':
 for k in sys.argv[1:]:
  if k.startswith('dev'):
   name,_,keys=k.partition(':');dev(name,keys.split(',')if keys else None)
  else:{'calibrate':calibrate,'fitguide':fitguide,'trial':trial}[k]()
