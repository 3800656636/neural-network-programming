"""A model-independent MSE decoder with unknown positive output amplitude."""
import torch
def match(cand,goal,rest):
 # Fit a single sensitivity per candidate. The idle option predicts exact rest.
 # Beta >= .40 prevents arbitrarily tiny perturbations from selecting motion.
 d=cand-rest[:,None,None]
 y=goal[:,None]-rest[:,None,None]
 beta=((d*y).sum((2,3,4))/d.square().sum((2,3,4)).clamp_min(1.e-10)).clamp(.4,1.6)
 cost=(y-d*beta[:,:,None,None,None]).square().mean((2,3,4))
 score=torch.cat([cost,y.square().mean((2,3,4))],1)
 return score.argmin(1),score,beta
if __name__=='__main__':
 from compile2 import *
 from guide import inputs
 import sys
 @torch.inference_mode()
 def test(key):
  m,w,ad,t=ready(key);names=read(M/f'align_{key}.json')['proposals'];vocab=tags(key,names)
  z=tensors(np.load(M/'dev_cam_z.npy'))
  for kind in ['white','blue','red','dev']:
   if kind=='dev':X,A,_=collect('dev');X=X[:,:3]
   else:X,A=inputs(z[['white','blue','red'].index(kind)::3])
   summary={}
   for mode in ['write','off','wrong','random']:
    b=[]
    for x,a in zip(X.split(6),A.split(6)):
     C=repeat(candidates(m,x,a,t),2);g,p,s=write(m,w,ad,repeat(x,2),repeat(a,2),vocab.repeat(len(x),1,1),mode=mode)
     y,cost,beta=match(C,g,p)
     b.append(y.reshape(-1,2).cpu().numpy())
    y=np.concatenate(b)
    summary[mode]=[int((y==np.arange(2)).sum()),int((y==2).sum()),int(y.size)]
   print(key,kind,summary,flush=True)
   dump(R/f'dev_{key}_{kind}.json',summary)
 for k in sys.argv[1]:test(k)
