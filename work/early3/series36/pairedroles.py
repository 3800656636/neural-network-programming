from roletransfer import *
# A donor's guard can be replaced by a 480-row static table of receiver codes. All subsequent execution is on the receiver.
class Table(nn.Module):
 def __init__(self,net,z):
  super().__init__();self.choose=net.choose;self.flow=net.flow
  self.register_buffer('z',z)
 def forward(self,s,t,p,c):
  a=self.z[s*5+t[:,0]]
  y=self.choose(cat(a,one(t[:,1],5),one(t[:,2],5)))
  w=self.flow(cat(a,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)))
  return cat(a[:,:3],y,w)
@torch.inference_mode()
def run():
 feats=np.load('raw/B_auto.npz');rows=[]
 # A separate, prechosen test bank. Fixed cyclic pairs, no accuracy-based selection.
 r=np.random.default_rng(632235);n=1024;t=programs(n,439511,r.integers(2,8,n));i=r.integers(0,96,n);im=emit(tk(i),928715)
 ref,ts=simulate(i,t);data=(t,im,i,ref,ts)
 pairs=tk(list(itertools.product(range(96),range(5))))
 emitters={};jobs=[]
 for j,s in enumerate(extra):
  v=extra[(j+1)%4]
  for level,a,b in [('seed','shallow','shallow'),('size','small','wide'),('arch','relu','shallow'),('arch','shallow','medium'),('size','wide','medium')]:
   jobs.append((s,v,a,b,level))
 for s,v,name,target,level in jobs:
  d=getnet(name,s);m=load_machine(S[extra.index(v)%3]);f=getnet(target,v)
  source=lambda k:torch.from_numpy(feats[f'{name}_{s}_{k}'])
  dest=lambda k:torch.from_numpy(feats[f'{target}_{v}_{k}'])
  left=source('code');right=dest('code')
  cost=(source('signature')[:,None]!=dest('signature')[None]).float().mean(2)
  # Table is generated solely by calling donor and matching learned dispatch signatures.
  donor=qc(d,*pairs.T)
  ix=torch.cdist(donor,left).argmin(1);q=right[cost.argmin(1)[ix]]
  rn=qc(f,*pairs.T)
  variant={'own':rn,'transfer':q,'shuffled':q.roll(71,0)}
  if donor.shape[1]==rn.shape[1]:variant['raw']=donor
  for kind,val in variant.items():
   tctrl=Table(f,val);rec=evaluate(m,'external',data,v,tctrl)
   res=dict(source=name,s=s,receiver=target,t=v,level=level,mode=kind,bytes=val.numel()*4,read=float((identify(f,val)==guard(*pairs.T)).float().mean()),complete=float((rec[:,0]<0).mean()))
   rows.append(res)
   emitters['_'.join(map(str,(name,s,target,v,kind)))]=val
  print(s,name,target,[z['complete']for z in rows[-len(variant):]],flush=True)
 dump('summary/H2_deploy.csv',rows)
 atomicnp('raw/H2_deploy.npz',**emitters)
if __name__=='__main__':run()
