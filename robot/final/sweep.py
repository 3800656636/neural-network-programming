from guidance import *
from scipy.stats import pearsonr
@torch.inference_mode()
def cache(names):
 from encode import encoder,batch
 from prepare import project
 net=encoder();pca=torch.load('weights/project.pt',weights_only=True,map_location='cuda')
 for t in names:
  out=D/f'{t}_sweep.npz'
  if out.exists():continue
  records=[D/f'sweep/{t}{i}.npz' for i in range(45)]
  imgs=[];ee=[]
  for f in records:
   with np.load(f)as data:imgs.append(data['obs']);ee.append(data['ee'])
  frames=np.asarray(imgs).reshape(-1,2,128,128,3)
  z=torch.cat([project(batch(net,frames[i:i+12]).half().float(),pca).half()for i in range(0,len(frames),12)])
  z=z.cpu().numpy().reshape(45,5,2,144,128)
  np.savez(out,x=z,ee=np.stack(ee))
  print(t,z.shape,flush=True)
def static(x):
 return x[:,None].expand(-1,3,-1,-1)
def get(t):
 with np.load(D/f'{t}_sweep.npz')as a:return tensors(a['x']),tensors(a['ee'][:,:,:2])
def movefit(v,poses,lam=.32):
 # Predict relative displacement from paired differences within one reset.
 n,k=v.shape[:2]
 x=(v-v.mean(1,keepdim=True)).reshape(n*k,144,256)
 y=(poses.mean(1,keepdim=True)-poses).reshape(n*k,2)
 mean=v[:,0].mean(0)
 G=torch.einsum('nsc,msc->snm',x,x)
 diag=G.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-9)
 G=G/diag[:,None,None]
 inv=torch.linalg.inv(G+torch.eye(len(x),device=x.device)*lam)
 pred=(inv@y).reshape(144,n,k,2)
 err=torch.linalg.solve(inv.reshape(144,n,k,n,k).diagonal(dim1=1,dim2=3).permute(0,3,1,2),pred).reshape(144,-1,2)
 skill=(1.-err.square().mean(1)/y.square().mean(0)).clamp_min(0.)
 # Concentrate on location-bearing sites. Same algorithm for every primitive.
 weights=skill.pow(4);weights=weights/weights.sum(0).clamp_min(1.e-7)
 reg=torch.einsum('sij,sd->dij',G,weights)
 coeff=torch.linalg.solve(reg+torch.eye(len(x),device=x.device)*lam,y.T.unsqueeze(-1)).squeeze(-1)
 model=torch.einsum('nsc,sd,dn->scd',x,weights/diag[:,None],coeff)
 return dict(base=mean,direction=model,skill=skill,weights=weights)
def estimate(h,g):return torch.einsum('...sc,scd->...d',h-g['base'],g['direction'])
@torch.inference_mode()
def fit(names):
 for t in names:
  m=getnet('k4'if t=='bowl'else 'tri');z,ee=get(t);y=target(t)
  v=loc(m,static(z[:,:,1].flatten(0,1))).reshape(len(z),5,144,256)
  f=movefit(v[:40],ee[:40]);pred=estimate(v,f)
  consistency=pred+ee-ee[:,:1];dev=consistency[40:]
  raw=pred[:,0];stored=read(R/f'aim_{t}.json')['0']['shift']
  print(t,'max',f['skill'].max(0).values.tolist(),'dev rms mm',(dev.std(1).mean(0)*1000).tolist(),'actual variability',(raw[:40].std(0)*1000).tolist(),flush=True)
  print('train correlation',[float(pearsonr(a,b).statistic) for a,b in zip(y[:40].cpu().numpy().T,raw[:40].cpu().numpy().T)],'absolute dev err',((y[40:]-raw[40:]).abs().mean(0)*1000).tolist(),flush=True)
  print('raw, active, future hand mm',torch.cat((tensors(list(stored.values())),raw[40:],y[40:]),1).mul(1000).round().cpu().tolist(),flush=True)
  save(R/f'near_{t}.json',{'shift':{str(i):v.tolist() for i,v in enumerate(raw.cpu().numpy())}})
  torch.save(dict(sha=digest(m),**f),M/f'near_{t}.pt')
if __name__=='__main__':cache(sys.argv[1:]);fit(sys.argv[1:])
