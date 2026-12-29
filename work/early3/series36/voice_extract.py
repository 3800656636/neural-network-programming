from voice_self import *
from stats36 import write
def load(i,kind=''):
 model=Listener();model.load_state_dict(torch.load(f'models/listener_{i}{kind}.pt',weights_only=True,map_location='cpu'))
 return model.eval().requires_grad_(False)
@torch.inference_mode()
def run():
 table=[]
 for i in range(6):
  f=dict(np.load(f'data/voiceArrays_{i}.npz'))
  out={}
  for extra in ('_start',''):
   m=load(i,extra)
   if extra=='':
    weights={k:a.numpy()for k,a in m.state_dict().items()if k.startswith(('gate','out'))}
    np.savez_compressed(f'models/voiceOutput_{i}.npz',**weights)
   for k,q in f.items():
    x=torch.tensor(q)
    results=[m(v) for v in x.split(128)]
    pred,p=[torch.cat(p)for p in zip(*results)]
    out[k+extra]=p.numpy()
    table.append(dict(fold=i,split=k,version=extra or 'trained',n=len(x),params=sum(p.numel()for p in m.parameters()),mse=float((pred-x).square().mean()),zero=float(x.square().mean()),unique=len(np.unique(p.flatten(1).numpy(),axis=0))))
    if extra=='':out['decoded'+k]=pred.numpy()
  print(i,table[-1],flush=True)
  np.savez_compressed(f'raw/voiceNative_{i}.npz',**out)
 write('summary/V_reconstruct.csv',table)
if __name__=='__main__':run()
