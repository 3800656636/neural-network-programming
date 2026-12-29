"""An external bandit uses one bit AFTER a complete simulation on a new reset.
It sees no predicates, affected coordinates, frame observations, forward responses or demonstrations.
Calibration and test seeds are disjoint. Candidate identity / gain are not told to the selector.
"""
from mix import *
import itertools
def hypotheses():
 for order in [('推合','移放'),('移放','推合')]:
  for w in [0.,.1,.2,.3,.4]:
   a,b=order
   yield f'{a}[+{w:.2f}×{b}];{b}'
def choose(bits,arms):
 # Flat beta(1,1) prior on each complete program. Ties go to the first arm.
 votes=np.ones((len(arms),2),dtype=int)
 for k,r in bits:votes[k,int(r)]+=1
 p=votes[:,1]/votes.sum(1)
 return int(p.argmax()),p.tolist()
def loadrows(name):
 f=S/(name+'.jsonl')
 return [json.loads(s)for s in f.read_text(encoding='utf8').splitlines()] if f.exists() else []
@torch.inference_mode()
def suite():
 conf=read(L/'plan/feedback.json')
 torch.manual_seed(576);key='A';engine=Interpreter(key);h0=engine.sha
 sim=Rig(key);prior=conf['prior'];options=list(hypotheses())
 def trial(tag,i,j,stage):
  match=[d for d in loadrows(tag) if d['i']==i and d['arm']==j]
  if match:return match[0]
  c=dict(tag=tag,program=options[j],pool='fresh',show=conf['show'] if stage=='test'else [])
  d=run_episode(engine,sim,i,c)
  d.update(arm=j,stage=stage,pool='fresh')
  with (S/(tag+'.jsonl')).open('a',encoding='utf8')as f:f.write(json.dumps(d,ensure_ascii=False)+'\n')
  return d
 try:
  rng=np.random.default_rng(270310)
  bits=[];chronicle=[]
  for i in conf['cal']:
   starts=set()
   for k in rng.permutation(len(options)).tolist():
    d=trial('F_search',i,k,'cal')
    starts.add(d['steps'][0]['frame_sha'])
    bit=bool(d['result']['stable'])
    bits.append([k,int(bit)])
    winner,post=choose(bits,options)
    chronicle.append(dict(i=i,arm=k,feedback=int(bit),leader=winner,beta_mean=post))
    print('cal',i,k,bit,'best',winner,round(post[winner],3),flush=True)
   assert len(starts)==1
  j,p=choose(bits,options)
  lock=dict(sha=h0,choice=j,program=options[j],table=options,p=p,cal=chronicle)
  f=R/'feedback_selection.json'
  if f.exists():assert read(f)==lock
  else:dump(f,lock)
  assert not set(conf['cal'])&set(conf['test'])
  print('Locked',j,options[j],p,flush=True)
  # No further updates. All three comparisons use exactly the same new resets.
  counts=np.zeros(3,dtype=int);frames=set()
  for i in conf['test']:
   starts=set()
   for k,(tag,q)in enumerate([('F_fixed',prior),('F_order',5),('F_best',j)]):
    d=trial(tag,i,q,'test')
    counts[k]+=d['result']['stable']
    starts.add(d['steps'][0]['frame_sha'])
   assert len(starts)==1 and not starts&frames
   frames.update(starts)
   print('locked trial',i,counts,flush=True)
  assert digest(engine.m)==h0
 finally:sim.close()
if __name__=='__main__':suite()
