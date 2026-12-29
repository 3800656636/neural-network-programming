"""Actor with no simulator imports. A command cannot set the motor bank directly in the edited arm."""
from basket_code import *
from base import getnet
from guide import apply as readloc,fit_guide
from operator3 import imagehash
from prepare import project
from encode import batch
def guide_features(m,net,pca,rgb):
 z=torch.cat([project(batch(net,rgb[i:i+12]).half().float(),pca).half().float()for i in range(0,len(rgb),12)])
 x=z[:,None].expand(-1,3,-1,-1)
 return torch.cat([m(*inputs(g))[1][:,-1]for g in x.split(8)])
@torch.inference_mode()
def fitguide():
 m=getnet('tri');net=encoder()
 pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 templates=read(M/'basket_templates.json')
 rules=[];stats={}
 for k,key in enumerate(BK):
  with np.load(BD/(key+'_approach.npz'))as f:rgb=f['rgb']
  features=guide_features(m,net,pca,rgb)
  delta=lambda h:h[ds.event(h)[1],:2]
  y=np.stack([delta(ds.get(key,i)[0])for i in range(45)])
  y=tensors(y-np.array(templates['paths'][k][11][:2]))
  g=fit_guide(features[:40],y[:40],.14,1.65)
  z=readloc(features[40:],g)
  rules.append(g)
  res=dict(zero=y[40:].abs().mean(0).tolist(),corrected=(z-y[40:]).abs().mean(0).tolist(),peak=g['skill'].max(0).values.tolist(),values=z.tolist())
  print(key,'dev precision mm',[np.round(np.array(res[x])*1000,2)for x in ('zero','corrected')],flush=True)
  stats[key]=res
 torch.save(dict(tri=digest(m),rules=rules),M/'basket_guide.pt')
 save(R/'basket_guide.json',stats)
class Actor:
 def __init__(self,need_cmd=True):
  torch.manual_seed(7491)
  if need_cmd:self.m,self.w,self.addr,self.vocab,self.options=loadmodel()
  else:self.m=getnet('tri')
  self.net=encoder()
  self.pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
  self.guide=torch.load(M/'basket_guide.pt',map_location='cuda',weights_only=True)
  self.bounded=torch.load(M/'basket_bounded.pt',map_location='cuda',weights_only=True)
  assert self.bounded['tri']==self.guide['tri']
  self.words=read(M/'basket_templates.json')['words']
  self.verify()
 def verify(self):assert digest(self.m)==self.guide['tri']
 @torch.inference_mode()
 def opcode(self,history,word,mode):
  j=self.words.index(word)
  if mode=='direct':return dict(choice=j,frame=imagehash(history),via='direct')
  z,a=inputs(embed(self.net,self.pca,history))
  out,rest,sel=write(self.m,self.w,self.addr,z,a,self.vocab[j:j+1],mode=mode)
  perm=torch.randperm(len(self.options),device='cuda')
  preds=candidates(self.m,z,a,self.options[perm])
  ind,dist,beta=match(preds,out,rest)
  sequence=perm.tolist()+[len(self.options)]
  chosen=sequence[int(ind)]
  return dict(choice=chosen,frame=imagehash(history),via=mode,margin=dist[0].cpu().numpy()[np.argsort(sequence)].tolist(),sites=sel[0].tolist(),change=float((out-rest[:,None]).norm()))
 @torch.inference_mode()
 def offset(self,k,images):
  f=guide_features(self.m,self.net,self.pca,images[None])
  z=readloc(f,self.guide['rules'][k])[0]
  if k==0:
   from basket_refine import estimate
   z[0]=estimate(f,self.bounded['rules'][k])[0,0]
  assert torch.isfinite(z).all()
  return dict(offset=z.clamp(-.031,.031).tolist(),raw=z.tolist(),frame=imagehash(images))
if __name__=='__main__':fitguide()
