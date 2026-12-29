from base import *
from guide import embed,inputs,fit_guide,apply
from track import getep,changes
@torch.inference_mode()
def cache():
 from encode import encoder
 net=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 for t in ['cup','pan','stove','bowl','close']:
  path=D/f'{t}_z.npz'
  if path.exists():continue
  withs=[]
  for i in range(45):
   with np.load(D/f'cal/{t}{i}.npz')as f:withs.append(np.stack([f['f'],f['w']]))
  arr=np.stack(withs)
  out=torch.cat([embed(net,pca,arr[i:i+3])for i in range(0,45,3)])
  z=out.half().reshape(len(arr),2,3,144,128).cpu().numpy()
  np.savez(path,x=z)
  print(t,z.shape,flush=True)
def xy(t,i):
 h,u=getep(t,i);b,e=max(changes(h),key=lambda v:v[1]-v[0]);return h[min(b+7,e-1),:2]
def sequences(t):
 with np.load(D/f'{t}_z.npz')as d:return tensors(d['x'])
def loc(m,z,k=-1):
 return torch.cat([m(*inputs(x))[1][:,k]for x in z.split(10)])
def target(t):
 y=tensors(np.array([xy(t,i)for i in range(45)]))
 if t=='bowl':
  pol=next(v for v in read(Path('lab/memory/templates_A.json'))if v['toggle'])
  y-=tensors(pol['mean'][11][:2])
 else:
  pol=next(v for v in read(M/'paths.json')if v['sources'][0][0]==t)
  y-=tensors(pol['way'][11][:2])
 return y
@torch.inference_mode()
def run():
 for group,tasks in [('tri',['cup','pan','stove']),('k4',['bowl'])]:
  m=getnet(group)
  for t in tasks:
   X=sequences(t);Y=target(t);record={}
   for cam in (0,1):
    H=loc(m,X[:,cam]);g=fit_guide(H[:40],Y[:40],.18,1.5);S=apply(H[40:],g)
    top=g['w'].sum(1).topk(32).indices
    print(t,cam,'absolute dev mm',(1000*Y[40:].abs().mean(0)).round(decimals=2).tolist(),'corr err',((S-Y[40:]).abs().mean(0)*1000).round(decimals=2).tolist(),'top',top[:5].tolist(),'skill',g['skill'].max(0).values.tolist(),flush=True)
    if cam==0:print('estimate, future hand offset',torch.cat([S,Y[40:]],1).mul(1000).round().cpu().tolist(),flush=True)
    record[str(cam)]=dict(shift={str(i+40):v.tolist()for i,v in enumerate(S.cpu().numpy())})
    torch.save(dict(sha=digest(m),guide=g,sites=top),M/f'aim_{t}_{cam}.pt')
   save(R/f'aim_{t}.json',record)
if __name__=='__main__':cache();run()
