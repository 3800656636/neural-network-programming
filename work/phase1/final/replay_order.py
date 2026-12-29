"""Post hoc paired audit. No new policies. Replay exactly the archived commands and image hashes.
No language or alternate predicate enters an action. Two parallel On predicates and a TurnOn are measured.
"""
from world import *
from calibrate import Arm,center,look
def data(f):
 return [json.loads(s) for s in f.read_text(encoding='utf8').splitlines() if s.strip()] if f.exists()else []
def hashimg(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
class Audit(Trial):
 def step(self,x):
  a=super().step(x)
  self.flow.append([bool(self.e.env._eval_predicate(y))for y in self.watch])
  return a
 def confirm(self,r):
  self.flow=[]
  self.watch=[['turnon','flat_stove_1']]+[['on',names[k],'flat_stove_1_cook_region']for k in ['cup','pan']]
  self.reset(r['index'],r['split'])
  assert self.init_hash==r['sim']['initsha']
  frames=self.observe()
  for op in r['trace']:
   assert hashimg(frames)==op['frame'],(r['id'],op['choice'])
   k=op['choice'];a=Arm(self.obs,self.step)
   if k==2:
    t=self.n;a.execute(k)
   else:
    assert k in (0,1)
    center(a,['cup','pan'][k])
    assert hashimg(look(self))==op['aim']['cameras']
    t=self.n;a.plan(k,op['shift'])
    a.move(7);a.move(8);a.move(9,v=.005);a.move(10,v=.004,hold=4)
    a.lift();a.finish()
   frames=self.observe()
   assert self.n-t==op['ticks']
  for k,v in self.score().items():assert r['sim'][k]==v,(k,v)
  h=np.array(self.flow)
  assert len(h)==self.n
  arrival=[int(v.argmax()+1) if v.any() else None for v in h.T]
  end=h[-5:].all(0).tolist()
  i=1 if r['scene']=='pot' else 2
  assert all(arrival[self.watch.index(g)]==t for g,t in zip(self.goals,r['sim']['first']))
  if r['tag']=='swap':i=3-i
  success=bool(end[0] and end[i] and ((arrival[i]<arrival[0]) if r['tag']=='reverse'else(arrival[i]>arrival[0])))
  return dict(id=r['id'],tag=r['tag'],scene=r['scene'],index=r['index'],start=self.init_hash,steps=len(h),
   queried=i,order=arrival,stable=end,actual=success,exclusive=bool(success and not h[:,3-i].any()),verified=True)
def run():
 out=R/'order_checks.jsonl'
 seen={x['id']for x in data(out)}
 source=R/'bench_native.jsonl'
 allrows=[x for x in data(source)if x['tag']in ('main','swap')]
 assert len(allrows)==len(set(x['id']for x in allrows))==200
 done=0;t0=time.time()
 for name in ['pot','fry']:
  cases=sorted([j for j in allrows if j['scene']==name and j['id']not in seen],key=lambda r:(r['index'],r['tag']))
  if not cases:continue
  e=Audit(name)
  try:
   for r in cases:
    q=e.confirm(r)
    with out.open('a',encoding='utf8')as f:f.write(json.dumps(q)+'\n')
    done+=1
    if done==1 or done%10==0:print('checked',len(seen)+done,q['id'],q['order'],round(time.time()-t0,1),flush=True)
  finally:e.close()
 q=data(out)
 assert len(q)==200
 for tag in ('main','swap'):
  u=[r for r in q if r['tag']==tag]
  print(tag,len(u),sum(r['actual']for r in u),sum(r['exclusive']for r in u))
if __name__=='__main__':run()
