"""Wrist approach precision from self-supervised pose changes on single-item tasks.
Per-site Student kernels keep a rarely activated token from dominating extrapolation.
"""
from basket_policy import *
def y_single(k,tbl,num=45):
 y=np.stack([(lambda h:h[ds.event(h)[1],:2])(ds.get(BK[k],i)[0])for i in range(num)])
 return tensors(y-np.array(tbl['paths'][k][11][:2]))
def component(A,B,norm):
 u=A/norm[:,None]
 v=B/norm[:,None]
 dot=torch.einsum('nsc,msc->snm',u,v)
 a=(u**2).sum(-1).T
 b=(v**2).sum(-1).T
 r=dot/((.5+a[:,:,None])*(.5+b[:,None,:])).sqrt()
 ds=(a[:,:,None]+b[:,None,:]-2*dot).clamp_min(0.)
 return .65*r+.35/(1+.45*ds)
def train_one(P,Y):
 # n examples, 144 native proposal vectors; each site must predict a physical displacement on held-out singles.
 mu=P.mean(0);X=P-mu
 scale=X.norm(dim=2).square().mean(0).sqrt().clamp_min(1.e-5)
 G=component(X,X,scale)
 one=torch.eye(len(X),device=P.device)
 U=torch.linalg.inv(G+.15*one+1.)
 err=(U@Y)/U.diagonal(dim1=1,dim2=2).unsqueeze(-1)
 skill=(1.-err.square().mean(1)/Y.square().mean(0)).clamp_min(0.)
 c=skill.pow(2.7);w=c/c.sum(0).clamp_min(1.e-8)
 K=torch.einsum('sij,sd->dij',G,w)
 Q=torch.linalg.inv(K+.045*one+1.)
 coeff=torch.einsum('dij,jd->id',Q,Y)
 return dict(mu=mu,X=X,scale=scale,skill=skill,w=w,coef=coeff)
def estimate(P,g):
 G=component(P-g['mu'],g['X'],g['scale'])
 return torch.einsum('sij,sd,jd->id',G,g['w'],g['coef'])+g['coef'].sum(0)
@torch.inference_mode()
def run():
 m=getnet('tri');net=encoder()
 pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 templates=read(M/'basket_templates.json')
 prev=torch.load(M/'basket_guide.pt',map_location='cuda',weights_only=True)
 out=[];rec={}
 for k,key in enumerate(BK):
  with np.load(BD/(key+'_approach.npz'))as f:rgb=f['rgb']
  y=y_single(k,templates)
  f=guide_features(m,net,pca,rgb)
  g=train_one(f[:40],y[:40]);reserved=y[40:]
  old=readloc(f[40:],prev['rules'][k]).clamp(-.031,.031)
  prediction=estimate(f[40:],g).clamp(-.031,.031)
  median=.5*(prediction+old)
  dev={j:r.tolist()for j,r in [('bounded',prediction),('linear',old),('equal',median),('observed',reserved)]}
  rec[key]=dev
  print(key,'mm error',flush=True)
  for j,z in [('bounded',prediction),('linear',old),('equal',median)]:
   diff=(z-reserved).cpu().numpy()*1000
   print(j,abs(diff).mean(0).round(1).tolist(),diff.round().astype(int).tolist(),flush=True)
  out.append(g)
 torch.save(dict(tri=digest(m),rules=out),M/'basket_bounded.pt')
 save(R/'basket_refine.json',rec)
if __name__=='__main__':run()
