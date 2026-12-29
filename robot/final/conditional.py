"""Online call of a frozen condition, plus the physically executed opposite action.
The RPC receives the disturbance only to apply at the actuator. The decision never sees it.
Only the first decision is randomized in branch comparisons, ensuring well-defined paired policies.
"""
from execute3 import *
import torch,datetime
from guide import embed
from operator3 import imagehash
from holding import operate,loadrule
from intervene import natural
from base import digest
@torch.inference_mode()
def decide(machine,rule,images,diagnose=True):
 x=embed(machine.net,machine.pca,images)
 m=machine.ms['tri']
 pred,h,g,s=operate(m,x)
 gate=g[:,-1,91]
 r=dict(frame=imagehash(images),gate=float(gate.item()),proceed=bool((gate<.5).item()))
 if diagnose:
  for mode in ('exchange','remote','random','same','rotate'):
   v,_,_=natural(m,x,rule,mode=mode)
   assert abs(v[0,0].item()-r['gate'])<1.e-5
   r[mode]=v[0,1:].tolist()
 return r
def do_one(sim,machine,rule,episode,stress,alternative=False,vid=False):
 # Deliberate open-loop first reach. Offset is not in the input of command/decide/guide.
 rng=np.random.default_rng(29873+episode*131)
 angle=rng.uniform(0,2*np.pi)
 mag=rng.uniform(.042,.070) if stress else 0.
 disturbance=mag*np.array([np.cos(angle),np.sin(angle)])
 rid=f'call_{episode}_{stress}_{int(alternative)}'
 sim.send('reset',i=episode,vid=vid)
 cmd,bank,z,rec=machine.command('tri',sim.frames(),'近移放')
 trace=[rec];gates=[];call=False;deliver=False
 arch=D/'precondition'
 arch.mkdir(exist_ok=True)
 if bank=='cup':
  sim.send('start',offset=disturbance.tolist())
  a=sim.frames();gates.append(decide(machine,rule,a,True))
  if not alternative:np.savez_compressed(arch/f'{rid}.npz',frames=a)
  deliver=gates[0]['proceed']!=alternative
  call=not deliver
  if call:
   sim.send('retry')
   cmd,bank,z,log=machine.command('tri',sim.frames(),'近移放');trace.append(log)
   if bank=='cup':
    sim.send('locate')
    shift,log['aim']=machine.guide('cup',z,sim.frames(),'edited')
    log['shift']=shift
    sim.send('grasp',offset=shift)
    gates.append(decide(machine,rule,sim.frames(),False))
    deliver=gates[-1]['proceed']
 result=sim.send('finish',deliver=deliver)
 if vid:np.savez_compressed(Path('final/trials')/(rid+'.npz'),v=np.load(sim.root/'replay.npy'))
 return dict(id=rid,episode=episode,stress=stress,disturbance=disturbance.tolist(),alternative=alternative,
             trace=trace,gates=gates,retry=call,deliver=deliver,sim=result)
def evidence(a,b):
 report=dict(init=a['sim']['initsha']==b['sim']['initsha'],firstframe=a['trace'][0]['frame']==b['trace'][0]['frame'],
             jointcommand=a['trace'][0]['choice']==b['trace'][0]['choice'])
 if a['gates']and b['gates']:
  report.update(common=a['gates'][0]['frame']==b['gates'][0]['frame'],
                samegate=abs(a['gates'][0]['gate']-b['gates'][0]['gate'])<1.e-5,opposite=a['retry']!=b['retry'],
                samephysical=a['sim']['physical'][0]==b['sim']['physical'][0])
 return report
def run(pilot=False):
 source=[Path('final')/f for f in ('conditional.py','loop_service.py','probegrip.py','holding.py','intervene.py','operator3.py','arm.py','world.py','calibrate.py','execute3.py','model/hold_cup.pt','model/tri.pt','plan/condition.md','plan/lock_main.json')]
 if not pilot:
  lock=P/'lock_loop.json'
  d={p.as_posix():sha(p)for p in source}
  if not lock.exists():save(lock,d)
  assert d==read(lock)
  fingerprint=sha(lock)
 else:fingerprint='pilot'
 out=R/('loop_trial.jsonl' if pilot else 'loop.jsonl')
 start=time.time()
 ids=[66601]if pilot else list(range(69230,69290))
 done={json.loads(s)['id']:json.loads(s)for s in out.read_text(encoding='utf8').splitlines()}if out.exists()else {}
 assert all(r['lock']==fingerprint for r in done.values())
 print(fingerprint,'seen',len(done),flush=True)
 engine=Machine(('tri',));rule=loadrule()
 assert rule['sha']==digest(engine.ms['tri'])and rule['gate']['at']==[91]
 sim=Client(False,'loop_service.py')
 try:
  for index,ep in enumerate(ids):
   for j in [0,1]:
    pair=[]
    for alt in [0,1]:
     rid=f'call_{ep}_{j}_{alt}'
     if rid not in done:
      d=do_one(sim,engine,rule,ep,j,bool(alt),index<10 or index%7==0)
      d['lock']=fingerprint;d['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
      with out.open('a',encoding='utf8')as f:f.write(json.dumps(d,allow_nan=False,ensure_ascii=False)+'\n')
      done[rid]=d
     pair.append(done[rid])
    check=evidence(*pair)
    print(ep,j,*[(r['retry'],r['sim']['stable'],[u['held']for u in r['sim']['physical']],[round(u['gate'],4)for u in r['gates']],r['sim']['steps'])for r in pair],
          [k for k,v in check.items()if not v],round(time.time()-start,1),flush=True)
   if index%10==0:engine.verify()
 finally:sim.close();engine.verify()
if __name__=='__main__':run('pilot'in sys.argv)

