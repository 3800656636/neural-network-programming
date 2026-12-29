from machine32 import *
from base36 import atomicnp
@torch.inference_mode()
def main():
 # Store fixed hidden states so downstream experiments need no active GPU.
 for tag,n,seed in [('trainD',16384,415031),('logical',4096,415110),('physical',2048,415121),('sweep',2048,415130),('algebra',4096,415141),('holdD',4096,415151),('dataE',12288,418830)]:
  p,v=sample(n,seed);im=images(p,v)
  d={'p':p,'v':v}
  for s in seeds:
   b,m=load(s)
   d[str(s)]=b(im)
  atomicnp('data/'+tag+'.npz',**d)
 for s in seeds:
  m=Interface(s)
  d={k:getattr(m,k) for k in ('W','D','bias','C','P','M','center')}
  d.update(left=m.m.left,right=m.m.right,L=m.b.read[0].weight,l=m.b.read[0].bias,R=m.b.read[2].weight,r=m.b.read[2].bias)
  atomicnp(f'data/interface{s}.npz',**d)
if __name__=='__main__':main()

