"""Five-step transfer to the published LeWM from an archived visual learner and proprioception.
No access to grade files, hidden simulator, test trajectories, k_p, k_v or target actions.
"""
from le_net import *
from stats36 import write
def sources():
 # The evaluator exports exactly the eight sets of four observational costs from a single calibration domain.
 p=home/'visual_source.npz'
 if Path('raw/H_dry_1.npz').exists()and Path('data/push/1_0000.npz').exists():
  costs=np.load('raw/H_dry_1.npz')['e_donor'][:8,1]
  proposals=np.load('data/push/1_0000.npz')['actions'][:8,:,-1]
  np.savez(p,loss=costs,candidates=proposals)
 d=np.load(p)
 mean=d['loss'].mean(0)
 cand=int(mean.argmin())
 a=d['candidates'].astype('d')
 R=np.linalg.lstsq(a[:,0],a[:,cand],rcond=None)[0]
 assert np.allclose(R.T@R,np.eye(2))
 f=np.load(home/'sensors.npz')
 D=np.zeros((2,5,5))
 residuals=[]
 for j in range(2):
  X=f['u'][j].transpose(0,2,1).reshape(-1,5)
  Y=f['step'][j].transpose(0,2,1).reshape(-1,5)
  for i in range(5):
   D[j,i,:i+1]=np.linalg.lstsq(X[:,:i+1],Y[:,i],rcond=None)[0]
  residuals.append(float(np.max(abs(X@D[j].T-Y))))
 B=np.linalg.solve(D[0],D[1])
 scale=D[1].sum()/D[0].sum()
 program=dict(rotation=R.tolist(),candidate=cand,loss=mean.tolist(),sensor_steps=D.tolist(),
              response=B.tolist(),residual=residuals,endpoint=float(scale))
 print('sources',cand,R.round(5),np.round(B@np.ones(5),5),scale,flush=True)
 return program,dict(angle=np.kron(np.eye(5),R),speed=np.kron(B.T,np.eye(2)),simple=np.eye(10)*scale)
class Patch:
 def __init__(self,n,K):
  self.n=n
  # Fit an internal change of coordinates only on random neutral commands, without physics observations.
  u=np.random.default_rng(902357).uniform(-.6,.6,(32,5,2))
  self.zero=n.preact(n.T(np.zeros((1,5,2))))
  X=(n.preact(n.T(u))-self.zero).cpu().numpy().astype('d')
  W=np.linalg.lstsq(u.reshape(-1,10),X,rcond=None)[0]
  self.rank=int(np.linalg.matrix_rank(W));self.cond=float(np.linalg.cond(W))
  assert self.rank==10
  self.read=n.T(np.linalg.pinv(W))
  self.w={k:n.T((v-np.eye(10))@W)for k,v in K.items()}
 def patch(self,h,key):
  return h+((h-self.zero)@self.read)@self.w[key]
 def apply(self,h,ops):
  for k in ops:h=self.patch(h,k)
  return h
@torch.inference_mode()
def deploy():
 n=Frozen(os.getenv('LE_DEVICE','cuda'))
 src,K=sources()
 K['reverse']=K['angle'].T
 p=Patch(n,K)
 src.update(rank=p.rank,condition=p.cond,weight_digest=n.dig,parameters=n.params)
 methods={'base':(), 'angle':('angle',), 'speed':('speed',), 'both':('angle','speed'), 'scalar':('angle','simple'),
          'input':None,'wrong':('reverse','speed')}
 # Forward a single image as an independent check on the cached features.
 zz=n.image(np.load(home/'obs000.npz')['rgb'][:,0])
 torch.testing.assert_close(zz,n.T(np.load(home/'z000.npy')[:,0]),atol=3e-5,rtol=2e-4)
 logs=[];t=time.time();E=0.;F=0.;V=0.;eq=0;pieces=[]
 for k in range(0,256,8):
  obs=np.load(home/f'obs{k:03d}.npz')
  a=n.T(obs['actions'])
  z=n.T(np.load(home/f'z{k:03d}.npy'))
  b,m=a.shape[:2]
  x=z[:,0,None,None,:].expand(-1,m,3,192).reshape(-1,3,192)
  target=z[:,1:]
  raw=a.reshape(-1,5,2)
  h=n.preact(raw)
  reference=n.preact((raw.flatten(1)@n.T(K['angle']@K['speed'])).reshape(-1,5,2))
  packet=[]
  for key,ops in methods.items():
   post=reference if ops is None else p.apply(h,ops)
   hist=torch.cat([p.zero[None].expand(len(h),2,-1),post[:,None]],1)
   y=n.predict(x,hist).reshape(b,m,192)
   if key=='both':
    E=max(E,float((reference-post).abs().max()))
    F=max(F,float((p.apply(h,('speed','angle'))-post).abs().max()))
    fused=y
   if key=='input':V=max(V,float((y-fused).abs().max()))
   costs=(y[:,None]-target[:,:,None]).square().mean(-1)
   assert torch.isfinite(costs).all()
   packet.append(costs.cpu().numpy())
  pieces.append(np.stack(packet,axis=1))
  if k%64==0:print('deployed',k,round(time.time()-t,2),E,F,V,flush=True)
 n.check()
 costs=np.concatenate(pieces)
 select=costs.argmin(-1)
 np.savez_compressed('raw/le_choices.npz',methods=np.array(list(methods)),select=select,cost=costs)
 src.update(action_equivalence=E,order_disagreement=F,latent_equivalence=V,
            same_decisions=float((select[:,3]==select[:,5]).mean()),n_scenes=len(costs))
 Path('summary/Le_program.json').write_text(json.dumps(src,indent=2),encoding='utf-8')
 print('agreement',src['same_decisions'],src['rank'],src['parameters'],flush=True)
if __name__=='__main__':deploy()
