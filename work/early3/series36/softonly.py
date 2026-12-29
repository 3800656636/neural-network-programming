# Host loads program images by ID and calls a frozen attention circuit. It cannot read the vocabulary or histories.
from pathlib import Path
import numpy as np,torch
torch.set_num_threads(1)
@torch.inference_mode()
def run():
 p=torch.tensor(np.load('state.npz')['p']);p0=p.clone()
 ids=torch.tensor(np.load('access.npz')['programID'])
 ans={};other=None
 for f in Path().glob('*.pt'):
  machine=torch.jit.load(str(f),map_location='cpu')
  mem=np.load(f.with_suffix('.npz'))
  tests=[('base','main',32.,[1.,1.])]
  if f.stem in ['word8r0','centroid']:
   tests+=[('weak','main',8.,[1.,1.]),('strong','main',128.,[1.,1.]),('noA','main',32.,[0.,1.]),('noB','main',32.,[1.,0.]),('half','main',32.,[1.,1.]),('int8','main',32.,[1.,1.])]
  if f.stem=='word8r0':
   for k in ('reshuffle','guard','wrong','mismatch','aliasA','aliasB'):tests.append((k,k,32.,[1.,1.]))
  for method,key,strength,mask in tests:
   args=[torch.tensor(mem[key+str(j)])for j in range(4)]
   if method=='half':args=[a.half().float()for a in args]
   if method=='int8':
    def quant(a):
     z=a.abs().amax((1,2),keepdim=True)/127.
     return (a/z).round().clamp(-127.,127.)*z
    args=[quant(a)for a in args]
   first=[];second=[]
   for start in range(0,len(p),256):
    sl=slice(start,start+256)
    a,b=machine(p[sl],*(param[ids[sl]]for param in args),torch.tensor(strength),torch.tensor(mask))
    first.append(a);second.append(b)
   a=torch.cat(first);b=torch.cat(second)
   assert torch.isfinite(a).all()
   if other is None:other=b
   assert torch.equal(b,other)
   ans[f.stem+'__'+method]=a.numpy()
 assert torch.equal(p,p0)
 ans['other']=other.numpy()
 np.savez_compressed('predictions.npz',**ans)
if __name__=='__main__':run()
