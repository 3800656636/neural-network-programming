"""Compile a distribution-mean shift into 32 native proposition edits.
The change is equivalent to centering the linear position guide. No claim against that analytical bypass.
"""
from mix import *
from offline_stats import conf,savecsv
class CamRig(Simulator):
 def __init__(self,key):
  self.t=tempfile.TemporaryDirectory(dir='lab/trials');self.root=Path(self.t.name).absolute()
  env=os.environ.copy();env['PYTHONPATH']=str(Path.cwd());env['OPENBLAS_NUM_THREADS']='1'
  self.child=subprocess.Popen(['sim/Scripts/python.exe','-B','lab/shift_camera.py',str(self.root),key],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',errors='replace')
def compile_camera(engine):
 m=engine.m;g=engine.g
 src=engine.styles[0]
 with np.load(L/'source/camera_shift.npz')as f:image=f['images']
 z=embed(engine.net,engine.pca,image)
 h=proposals(m,z)
 change=src-h.mean(0)
 # Contribution of each native mean shift to the two-dimensional frozen guide output.
 jac=torch.einsum('nsc,sd,nd->scd',g['X'],g['W'],g['coeff'])
 K=(change[...,None]*jac).sum(1)
 b=K.sum(0)
 sites=K.square().sum(1).topk(32).indices
 design=K[sites].double().T
 # Closest set of 32 correction coefficients to one that reproduces the full shift in guide space.
 coef=1.+torch.linalg.pinv(design)@(b.double()-design.sum(1))
 value=5*change[sites]*coef.float()[:,None]
 bundle=dict(sites=sites,delta=value,b=b,key=engine.key,sha=engine.sha)
 torch.save(bundle,M/f'cam_{engine.key}.pt')
 dump(R/f'cam_{engine.key}.json',dict(indices=sites.cpu().numpy(),drift=-b.cpu().numpy(),masses=coef.cpu().numpy(),sha=engine.sha,training_only=True))
 print('camera calibration',b.cpu().numpy(),coef.min().item(),coef.max().item(),flush=True)
 return bundle
def estimate(engine,frames,bundle,treatment):
 z=embed(engine.net,engine.pca,frames);x,a=inputs(z)
 raw=align_pos(proposals(engine.m,z),engine.g)[0]
 site=bundle['sites'];where=site
 if treatment=='wrong':where=(site+53)%144
 if treatment=='raw':f=raw
 else:
  edit=Program(where[None]+576,bundle['delta'][None],x.new_ones((1,32)))
  v=engine.m(x,a,edit)[1]
  # The guide sees a mean of all five rounds. The written state goes through its actual forward pass.
  f=align_pos(v.mean(1),engine.g)[0]
  if treatment=='write':torch.testing.assert_close(f,raw+bundle['b'],rtol=1.e-3,atol=2.e-6)
 return np.clip(.85*f.cpu().numpy(),-.033,.033),dict(raw_xy=raw.cpu().tolist(),after_xy=f.cpu().tolist(),test_center_error=float((f-raw-bundle['b']).abs().max()))
def simulate(engine,sim,i,group,bundle):
 treatment=group['method'];tag=group['tag'];show=i in [50,51,58,59]
 sim.send(op='reset',index=i,pool='official',view=3,show=show)
 steps=[];line='移放[+0.21×推合];推合'
 for t,cmd in enumerate(parse(line)):
  im=sim.images()
  call,logs=program_step(engine,im,cmd,'write',False,True)
  if t==0:
   new,extra=estimate(engine,im,bundle,treatment);logs.update(extra);call['offset']=new.tolist()
   logs['shift']=call['offset'];logs['guide_edit']=treatment
  c=sim.send(op='call',**call);steps.append(dict(logs,**c))
 res=sim.send(op='score')
 if show:
  (S/tag).mkdir(exist_ok=True);np.savez_compressed(S/tag/f'{i}.npz',images=np.load(sim.root/'snaps.npy'))
 return dict(key=engine.key,i=i,view=3,mode=treatment,adapt=treatment!='raw',program=line,steps=steps,result=res)
@torch.inference_mode()
def suite():
 torch.manual_seed(428)
 d=read(L/'plan/camera.json');engine=Interpreter('A')
 bundle=compile_camera(engine);sim=CamRig('A')
 try:
  for group in d['groups']:
   tag=group['tag'];f=S/(tag+'.jsonl')
   rows=[]if not f.exists()else[json.loads(v)for v in f.read_text(encoding='utf8').splitlines()]
   for i in group['ids']:
    if i in [x['i']for x in rows]:continue
    record=simulate(engine,sim,i,group,bundle)
    with f.open('a',encoding='utf8')as g:g.write(json.dumps(record,ensure_ascii=False)+'\n')
    rows.append(record)
    print(tag,i,record['result']['last'],sum(q['result']['stable']for q in rows),len(rows),flush=True)
   assert digest(engine.m)==engine.sha
 finally:sim.close()
if __name__=='__main__':suite()
