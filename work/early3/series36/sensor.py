from base36 import *
from scipy.cluster.vq import kmeans2
seeds=list(range(6101,6109))
class Sensor(nn.Module):
 def __init__(self,d=24):
  super().__init__()
  self.encoder=nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,d))
  self.prop=nn.Sequential(nn.Linear(2*d,64),nn.SiLU(),nn.Linear(64,d),nn.LayerNorm(d))
  self.gate=nn.Linear(2*d,d)
  self.out=nn.Sequential(nn.Linear(d,48),nn.SiLU(),nn.Linear(48,12))
 def forward(self,x,trace=False,program=None):
  # The history difference is on the sensor channels, with no decoder for position/velocity, no command during training.
  z=self.encoder(x[:,1]-x[:,0]);h=torch.zeros_like(z);states=[]
  for j in range(3):
   p=self.prop(torch.cat([z,h],1))
   states.append(p)
   if program is not None:p=program[:,j] if program.ndim==3 else program
   a=self.gate(torch.cat([p,h],1)).sigmoid()
   h=h+a*(p-h)
  y=x[:,1]+self.out(h)
  return (y,torch.stack(states,1),h) if trace else y
def get(s):
 net=Sensor();net.load_state_dict(torch.load(f'models/sensor_{s}.pt',weights_only=True,map_location='cpu'))
 return net.eval().requires_grad_(False)
def events(s,k):return torch.from_numpy(np.load(f'data/anon_{s}.npz')[k])
def train(s):
 torch.manual_seed(71503+s)
 net=Sensor();obs=events(s,'train')
 opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.001)
 steps=1600;batch=torch.randint(len(obs),(steps,256),generator=torch.Generator().manual_seed(s+6210))
 for j,i in enumerate(batch):
  opt.param_groups[0]['lr']=.0025*(.1+.9*math.cos(j*math.pi*.5/steps)**2)
  opt.zero_grad(set_to_none=True)
  l=F.mse_loss(net(obs[i,:2]),obs[i,2]);l.backward();opt.step()
 torch.save(net.state_dict(),f'models/sensor_{s}.pt')
 print(s,npar(net),float(l.detach()),flush=True)
def fitc(p,k,s):
 x=p.reshape(-1,p.shape[-1])
 best=np.inf
 for repeat in range(5):
  c,j=kmeans2(x,k,iter=60,minit='++',seed=s+191*repeat)
  err=((x-c[j])**2).sum(1).mean()
  if err<best:chosen=c;best=err
 return chosen
def membership(p,c):
 return torch.cdist(p.flatten(0,1),c).argmin(1).reshape(p.shape[:2])
@torch.inference_mode()
def extract(s):
 net=get(s);result={};report=[]
 for name in ['discover','feedback','held']:
  z=events(s,name);x=z[:,:2]
  y,p,h=net(x,True)
  assert p.shape==(len(z),3,24)
  result[name+'_all']=p
  result[name+'_pred']=y
  report.append(dict(seed=s,split=name,n=len(z),dim=p.shape[-1],ticks=p.shape[1],params=npar(net),predRMSE=float((y-z[:,2]).square().mean().sqrt()),persistRMSE=float((x[:,1]-z[:,2]).square().mean().sqrt()),deltaRMSE=float((2*x[:,1]-x[:,0]-z[:,2]).square().mean().sqrt())))
 # Centers are fit only to proposals. All occurrences and all inference ticks are equally weighted.
 for k in [4,8,12,16,24]:
  c=torch.from_numpy(fitc(cpu(result['discover_all']),k,s))
  result[f'centers_{k}']=c
  out=[]
  for name in ['discover','feedback','held']:
   z=events(s,name);p=result[name+'_all']
   assign=membership(p,c)
   result[f'ids_{k}_{name}']=assign
   response=net(z[:,:2],program=c[assign])
   result[f'rec_{k}_{name}']=response
  # Mean programmed change under sensor interventions. No world truth or word pairing.
  probe=events(s,'discover')[:512,:2]
  effect=torch.stack([net(probe,program=v.expand(len(probe),-1))-probe[:,1]for v in c])
  result[f'effect_{k}']=effect.mean(1)
 atomicnp(f'raw/anonymous_{s}.npz',**result)
 return report
def run():
 report=[]
 for s in seeds:
  if not Path(f'models/sensor_{s}.pt').is_file():train(s)
  report.extend(extract(s))
  print(s,report[-1],flush=True)
  dump('summary/C_sensor.csv',report)
if __name__=='__main__':run()
