"""Fresh execution of the natural counterfactual, with independent simulator resets.
The same site and displaced site are both executed online on *every* paired trial.
Only the output of the recomputed fifth comparator determines the motor branch.
"""
import conditional as call
from conditional import R,P,M,Path,read,sha,save,Client,Machine,loadrule,digest,np,json,datetime,time
from intervene import natural
from operator3 import imagehash
from guide import embed
import torch,sys
clean=call.decide
@torch.inference_mode()
def replace(machine,rule,images,diagnose=True):
 if not diagnose:return clean(machine,rule,images,False)
 m=machine.ms['tri']
 x=embed(machine.net,machine.pca,images)
 z,_,_=natural(m,x,rule,mode=replace.mode)
 return dict(frame=imagehash(images),gate=float(z[0,1].item()),proceed=bool(z[0,1].item()<.5),
             orig=float(z[0,0]),diagnostic=z[0,2:].tolist(),mode=replace.mode)
def run():
 lock=P/'lock_live.json'
 d={q.as_posix():sha(q)for q in [Path('final/live_edit.py'),P/'lock_loop.json',P/'online_check.md']}
 if not lock.exists():save(lock,d)
 assert read(lock)==d
 for k,v in read(P/'lock_loop.json').items():assert sha(Path(k))==v
 lk=sha(lock);out=R/'loop_online.jsonl'
 done={json.loads(r)['id']:json.loads(r)['lock']for r in out.read_text(encoding='utf8').splitlines()}if out.exists()else {}
 assert set(done.values()).issubset({lk})
 engine=Machine(('tri',));rule=loadrule();assert digest(engine.ms['tri'])==rule['sha']
 sim=Client(False,'loop_service.py');call.decide=replace;old=call.D;call.D=sim.root
 t=time.time()
 try:
  for ep in range(69230,69290):
   for stress in [0,1]:
    for mode in ['exchange','remote']:
     uid=f'causal_{ep}_{stress}_{mode}'
     if uid in done:continue
     replace.mode=mode
     a=call.do_one(sim,engine,rule,ep,stress)
     a.update(id=uid,mode=mode,lock=lk,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
     with out.open('a',encoding='utf8')as f:f.write(json.dumps(a,ensure_ascii=False,allow_nan=False)+'\n')
     if ep<69234 or ep%3==0:print(uid,a['retry'],a['sim']['stable'],round(time.time()-t,1),flush=True)
   if ep%5==0:engine.verify()
 finally:sim.close();engine.verify();call.decide=clean;call.D=old
if __name__=='__main__':run()

