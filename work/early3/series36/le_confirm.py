"""One untouched scene split. The evaluator and planner run under different Python installations."""
from pathlib import Path
import numpy as np,json,hashlib,sys
home=Path('data/lewm')
src=home/'locked'
src.mkdir(exist_ok=True)
lock=src/'manifest.json'
files=['docs/LeWM独立复核.md','le_scene.py','le_net.py','le_score.py','le_plan.py','le_stable.py','le_stablescore.py','le_confirm.py',
      'data/lewm/metric.npz','data/lewm/weights.pt','data/lewm/action_stats.npz','summary/Le_program.json']
def manifest():
 def sha(name):
  h=hashlib.sha256()
  with open(name,'rb')as f:
   while x:=f.read(262144):h.update(x)
  return h.hexdigest()
 return {name:sha(name) for name in files}
def make():
 from le_scene import generate,Record
 e=Record()
 for k in range(0,128,8):
  dest=src/f'obs{k}.npz';g=src/f'end{k}.npz'
  if dest.exists() and g.exists():continue
  p=[generate(e,500000+i)for i in range(k,k+8)]
  for j,f in enumerate((dest,g)):
   np.savez_compressed(f,**{s:np.stack([row[j][s]for row in p])for s in p[0][j]})
  if k%32==0:print('data',k,flush=True)
def score():
 from le_stablescore import report
 b=[dict(np.load(src/f'end{k}.npz'))for k in range(0,128,8)]
 g={key:np.concatenate([x[key]for x in b])for key in b[0]}
 a=np.load(src/'decisions.npz')['ix']
 assert np.array_equal(g['seed'],82374200+500000+np.arange(128))
 report(a,g,'locked','Le_confirm')
def predict():
 from le_plan import Frozen,Patch,torch,os
 with torch.inference_mode():
  f=json.loads(Path('summary/Le_program.json').read_text(encoding='utf8'))
  n=Frozen(os.getenv('LE_DEVICE','cuda'))
  assert f['weight_digest']==n.dig
  K=dict(angle=np.kron(np.eye(5),np.array(f['rotation'])),speed=np.kron(np.array(f['response']).T,np.eye(2)))
  p=Patch(n,K);P=n.T(np.load(home/'metric.npz')['P'])
  allcost=[]
  for k in range(0,128,8):
   pack=np.load(src/f'obs{k}.npz')
   rgb=pack['rgb'].reshape(-1,224,224,3)
   z=torch.cat([n.image(rgb[j:j+14])for j in range(0,len(rgb),14)]).reshape(8,7,192)
   raw=n.T(pack['actions']).reshape(-1,5,2)
   x=z[:,0,None,None,:].expand(-1,48,3,192).reshape(-1,3,192)
   h=p.apply(n.preact(raw),('angle','speed'))
   hist=torch.cat([p.zero[None].expand(len(h),2,-1),h[:,None]],1)
   err=n.predict(x,hist).reshape(len(z),1,48,192)-z[:,1:,None]
   costs=torch.stack([err.square().mean(-1),(err@P).square().mean(-1)],1)
   assert torch.isfinite(costs).all()
   allcost.append(costs.cpu().numpy())
  n.check();a=np.concatenate(allcost)
  np.savez_compressed(src/'decisions.npz',ix=a.argmin(-1),costs=a)
  print('decisions',a.shape,flush=True)
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='lock':
  if not lock.exists():
   assert not list(src.glob('*.npz'))
   lock.write_text(json.dumps(manifest(),ensure_ascii=False,indent=2),encoding='utf8')
  print('locked',hashlib.sha256(lock.read_bytes()).hexdigest(),flush=True)
 assert manifest()==json.loads(lock.read_text(encoding='utf8'))
 if cmd=='make':make()
 if cmd=='predict':predict()
 if cmd=='score':score()
