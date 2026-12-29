from holding import *
from grade import table,gold
def natural(m,x,rule,steps=1,sites=1,mode='exchange',sample=None):
 # Evaluate both directions. Donor determined solely by the frozen gate, before gold is read.
 a=actions(x);p,h,g,s=operate(m,x)
 loc=int(rule['gate']['at'][0])
 start=4-steps
 ids=torch.cat([torch.tensor([loc],device='cuda'),rule['sites'][rule['sites']!=loc]])[:sites]
 y=(g[:,-1,loc]>.5).long()
 if sample is None:
  donor=rule['proto'][1-y]if mode!='same'else rule['proto'][y]
 else:donor=sample
 ks=range(start,4)
 dev=torch.cat([donor[:,k,ids]-h[:,k,ids]for k in ks],1)
 adr=torch.cat([ids+k*144 for k in ks])[None].expand(len(x),-1)
 if mode=='remote':adr=adr//144*144+(adr+53)%144
 elif mode=='mirror':dev=-dev
 elif mode=='rotate':dev=dev.roll(79,-1)
 elif mode=='random':
  rng=torch.Generator(device='cuda').manual_seed(109)
  v=torch.randn(dev.shape,device='cuda',generator=rng)
  dev=v*(dev.norm(dim=-1,keepdim=True)/v.norm(dim=-1,keepdim=True))
 elif mode=='disable':dev*=0.
 q,w,f,u=operate(m,x,Program(adr,dev,torch.ones_like(adr,dtype=dev.dtype)))
 att=lambda j:torch.stack([p[:,loc].sub(q[:,loc]).square().mean(1), (p-q).square().mean((1,2)),h[:,4,loc].sub(w[:,4,loc]).norm(dim=-1),dev.norm(dim=(1,2))],1)
 return torch.cat([g[:,-1,loc,None],f[:,-1,loc,None],att(0)],1),q,p
@torch.inference_mode()
def probe():
 rule=loadrule();m=getnet('tri')
 x,ids=traces('cup','dev')
 ans={}
 for st,size in [(1,1),(1,8),(1,32),(2,8),(4,8)]:
  l={}
  for mode in ['exchange','remote','rotate','random','same']:
   a,q,p=natural(m,x[:,:3],rule,st,size,mode)
   u=a.cpu().numpy();l[mode]=dict(flip=int(((u[:,0]>.5)!=(u[:,1]>.5)).sum()),gate=float(abs(u[:,0]-u[:,1]).mean()),movement=np.mean(u[:,2:],0).tolist(),loss=float(((x[:,3]-q)**2).mean()-((x[:,3]-p)**2).mean()))
  ans[f'{st}_{size}']=l
  print(st,size,'flip,gap',[(k,v['flip'],round(v['gate'],3))for k,v in l.items()],flush=True)
 save(R/'intervene_dev.json',ans)
if __name__=='__main__':probe()
