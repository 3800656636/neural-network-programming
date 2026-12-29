# Calibration of width effects and frozen forecasts. The future labels are not parameters of the forecaster.
from base36 import *
folder=Path('../finance/premise/program15')
sys.path.insert(0,str(folder.absolute()))
import backbone as B
B.device='cpu';torch.set_num_threads(1)
devices=[f'{a}_{s}_both'for s in (91,92)for a in ['att','cnn','gru']]
def getmodel(name):
 m=B.make(name)
 m.load_state_dict(torch.load(folder/f'A_{name}_plain.pt',weights_only=True,map_location='cpu'))
 return m.eval().requires_grad_(False)
def trace(m,x,k=9):
 H=m.encode(x);h=m.empty(x);mems=[h];vec=[]
 for i in range(k):
  h,v=m.step(H,h)
  mems.append(h);vec.append(v)
 return H,mems,torch.stack(vec,1)
def intervene(m,H,mem,centers,slots,ids,gain,n):
 u=mem[9-n];row=torch.arange(len(u))
 # Gates continue to depend on the original input, memory, and peer writes.
 def patch(layer):
  def edit(module,args,p):
   addr=slots[ids];use=(addr//2)==layer
   j=row[use];k=addr[use]%2
   q=p.clone();q[j,k]=torch.lerp(p[j,k],centers[ids[use]],gain)
   return q
  return edit
 handles=[m.cells[l].norm.register_forward_hook(patch(l)) for l in range(2)]
 try:
  for _ in range(n):u,_=m.step(H,u)
 finally:
  for h in handles:h.remove()
 return m.read(u)
def compile_names(m,dev,c,slot):
 H,mem,v=trace(m,dev)
 base=m.read(mem[-1]);effects=[]
 for i in range(len(c)):
  p=intervene(m,H,mem,c,slot,torch.full((len(dev),),i),1,1)
  effects.append((p[:,:,1].log()-base[:,:,1].log()).mean(1))
 e=torch.stack(effects)
 dec,inc=e.mean(1).argmin().item(),e.mean(1).argmax().item()
 # Read a simple condition from the native proposition sequences as a separate, calibrated interface.
 W=v[:,:3].flatten(1)
 mu=W.mean(0,keepdim=True);cen=(W-mu).double()
 proxy=dev[:,-10:].std(1).clamp_min(.05).log()-dev[:,:10].std(1).clamp_min(.05).log()
 y=proxy.sign().double()
 A=cen.T@cen;w=torch.linalg.solve(A+.03*A.trace()/len(A)*torch.eye(len(A)),cen.T@y)
 return e,dec,inc,mu,w.float()
def forecast(m,x,c,slot,dec,inc,mu,w):
 H,mem,v=trace(m,x)
 base=m.read(mem[-1]);bank={'base':base}
 # Counterfactual interventions on identical inputs. No access to the next block for selection.
 choose=x[:,-10:].std(1)>x[:,:10].std(1)
 read=((v[:,:3].flatten(1)-mu)@w)>0
 side=choose.reshape(-1,10).roll(3,1).flatten()
 def request(a):return torch.where(a,inc,dec)
 for length in [1,3,9]:
  for gain in [.25,.5,1.]:
   bank[f'prog_{length}_{gain}']=intervene(m,H,mem,c,slot,request(choose),gain,length)
 for test,key in [(~choose,'inverted'),(side,'other'),(read,'premise'),(torch.ones_like(choose),'wide'),(torch.zeros_like(choose),'narrow')]:
  bank[key]=intervene(m,H,mem,c,slot,request(test),.5,1)
 assert torch.equal(intervene(m,H,mem,c,slot,request(choose),0.,9),base)
 assert torch.equal(m(x)[:,-1],base)
 for a in [.0125,.025,.05,.1,.2,.4]:
  alt=base.clone();alt[:,:,1]*=torch.exp((2*choose.float()-1)[:,None]*a)
  bank[f'output_{a}']=alt
 for f in [.75,.85,.925,1.,1.075,1.15,1.25,1.5]:
  alt=base.clone();alt[:,:,1]*=f
  bank[f'scale_{f}']=alt
 # History volatility and zero conditional mean, using a fixed t_5 scale-to-RMS conversion.
 pre=base*0;pre[:,:,1]=x.std(1)[:,None].clamp_min(.05)*math.sqrt(.6)
 bank['history']=pre
 return dict(**bank,condition=choose,read=read)
@torch.inference_mode()
def main():
 d=np.load(folder/'windows.npz')
 for name in devices:
  m=getmodel(name);sig=digest(m);z=np.load(folder/f'{name}.npz')
  c=torch.tensor(z['c'],dtype=torch.float32);slot=torch.tensor(z['slot'],dtype=torch.long)
  e,dec,inc,mu,w=compile_names(m,torch.from_numpy(d['dev']),c,slot)
  atomicnp('raw/FN_keys_'+name+'.npz',centers=c,slot=slot,effects=e,dec=dec,inc=inc,conditionMean=mu,reader=w)
  for split in ['val','main','extra']:
   x=d[split]
   assert np.all(np.diff(d[split+'days'].ravel())>0)
   out=forecast(m,torch.from_numpy(x[:-10]),c,slot,dec,inc,mu,w)
   atomicnp('raw/FN_'+name+'_'+split+'.npz',**out)
  assert digest(m)==sig
  print(name,npar(m),dec,inc,float(e[dec].mean()),float(e[inc].mean()),flush=True)
if __name__=='__main__':main()

