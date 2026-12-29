from sensor import Sensor
from base36 import *
torch.set_num_threads(1)
def train(s):
 fp=Path(f'models/letters_{s}.npz')
 if fp.is_file():return
 torch.manual_seed(s+220059)
 obs=torch.from_numpy(np.load(f'data/words30/camera_{s}.npz')['train'])
 model=Sensor();assert npar(model)==9508
 steps=2400; batch=torch.randint(len(obs),(steps,256),generator=torch.Generator().manual_seed(s+17005))
 opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.001)
 losses=[];tic=time.time()
 for j,idx in enumerate(batch):
  opt.param_groups[0]['lr']=.0025*(.1+.9*math.cos(j*math.pi*.5/steps)**2)
  opt.zero_grad(set_to_none=True)
  x=obs[idx]
  e=F.mse_loss(model(x[:,:2]),x[:,2]);e.backward();opt.step()
  if j%200==199:losses.append(float(e.detach()))
 model.eval().requires_grad_(False)
 with torch.no_grad():
  y,p,_=model(obs[:512,:2],True)
  assert torch.isfinite(y).all()and p.shape==(512,3,24)
  weights={k:v.numpy()for k,v in model.state_dict().items()}
  stats=dict(seed=s,losses=losses,steps=steps,seconds=time.time()-tic,params=npar(model))
  jdump(f'raw/letters_{s}.json',stats)
  atomicnp(fp,test=y,first=p,**weights)
 print(s,stats['seconds'],losses[-1],flush=True)
if __name__=='__main__':
 for s in map(int,sys.argv[1:]):train(s)

