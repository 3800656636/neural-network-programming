"""Native proposition protection. All statistics come from clean individual skills.
Motion hints are predicted from egocentric *propositions*, never from pose, camera labels or contacts.
"""
from sweep import *
from machine import Program
from bank import fetch
def tube(m,x,program=None):
 p,v,g,s=m(*inputs(x),program)
 return p[:,-1],v,g
def aslinear(g):
 d=torch.einsum('nsc,sd,nd->scd',g['X'],g['W'],g['coeff'])
 return dict(direction=d,base=g['base'],bias=g['coeff'].sum(0))
def decode(v,g):return torch.einsum('...sc,scd->...d',v-g['base'],g['direction'])+g['bias']
def rootfit(w,ee,y):
 # Determine which sites respond to translation and explain variations in where the demonstration closed.
 avg=w[:,0].mean(0);x=(w-w.mean(1,keepdim=True)).flatten(0,1)
 u=(ee.mean(1,keepdim=True)-ee).flatten(0,1)
 g=torch.einsum('nsc,msc->snm',x,x);diag=g.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-9)
 inv=torch.linalg.inv(g+torch.diag_embed(diag[:,None].expand(-1,len(x))*.4))
 q=inv@u
 directions=torch.einsum('nsc,snd->scd',x,q)
 measures=torch.einsum('nsc,scd->nsd',w[:,0]-avg,directions)
 yc=y-y.mean(0);cov=(measures*yc[:,None]).mean(0)
 rho=cov/measures.square().mean(0).sqrt().clamp_min(1.e-6)/yc.square().mean(0).sqrt()
 sens=measures.std(0)
 # Favor sites that represent both object differences and the learned local coordinate frame.
 weight=(rho.clamp(0.,.85)**4)*(sens/.012).clamp(0,1.)**2
 mask=weight.topk(24,0).indices;weight=weight*torch.zeros_like(weight).scatter(0,mask,1.)
 weight/=weight.sum(0).clamp_min(1.e-10)
 d=directions*weight[:,None];loc=torch.einsum('nsc,scd->nd',w[:,0]-avg,d)
 scale=((loc*yc).sum(0)/loc.square().sum(0).clamp_min(1.e-6)).clamp(.7,2.3)
 return dict(base=avg,direction=d*scale,bias=y.median(0).values,rho=rho,importance=weight)
def transport(g,V):
 # Kernel ridge transfer from the intrinsic wrist representation to the original 12x12 proposition field.
 X=V-V.mean(0);n=len(X)
 weights=g['w'].sum(1);weights=weights/weights.sum().clamp_min(.01)
 diag=X.square().sum(2).mean(0)
 scaled=X*(weights/diag.clamp_min(1.e-7)).sqrt()[None,:,None]
 norm=scaled.square().sum((1,2)).mean().clamp_min(1.e-7)
 gram=scaled.flatten(1)@scaled.flatten(1).T/norm
 return dict(base=V.mean(0),kernel=X*(weights/diag.clamp_min(1.e-7))[None,:,None]/norm,
  inv=torch.linalg.inv(gram+.25*torch.eye(n,device=V.device)))
def warp(K,V):
 u=(V-K['base']).flatten(1)@K['kernel'].flatten(1).T@K['inv']
 return u-u.mean(1,keepdim=True)+1./u.shape[1]
@torch.inference_mode()
def fitone(t):
 m=getnet('k4' if t=='bowl'else 'tri')
 X=sequences(t)[:,0];Y=target(t)
 Z,ee=get(t);H=loc(m,static(Z[:,:,1].flatten(0,1))).reshape(45,5,144,256)
 F=loc(m,X);state=torch.cat([tube(m,x)[1][:,3]for x in X.split(8)])
 g=fit_guide(F[:40],Y[:40],.18,1.5)
 wd=fit_guide(H[:40,0],Y[:40],.2,1.65)
 u=rootfit(H[:40],ee[:40],Y[:40]);w=aslinear(wd);ext=aslinear(g)
 K=transport(wd,H[:40,0])
 addresses=g['w'].sum(1).topk(32).indices
 v=F[:40];avg=v.mean(0);amp=(v-avg).square().mean((0,2)).sqrt().clamp_min(1.e-5)
 s=dict(sha=digest(m),ext=ext,w=w,u=u,sites=addresses,K=K,ref=state[:40,addresses],clean=F[:40,addresses],
       scale=amp,seeds=Y[:40])
 torch.save(s,M/f'shield_{t}.pt')
 q=Junction(m,t)
 clean=q.run(X[40:],Z[40:,0,1]);c=clean['log']
 print(t,'dev: raw/ego/relative/edited mm',flush=True)
 print((torch.cat([c[j]for j in ['raw','wrist','relative','protected','affinity','anomaly']],1)*1000).round().cpu().tolist(),flush=True)
 print('train weight',float(g['w'][addresses].sum()/2),float(wd['w'].sum()/2),flush=True)
class Junction:
 def __init__(self,m,t):
  self.m=m;self.key=t
  self.s=torch.load(M/f'shield_{t}.pt',map_location='cuda',weights_only=True)
  assert self.s['sha']==digest(m)
 def run(self,z,wrist,ablate=False):
  s=self.s;m=self.m;B=len(z)
  f,H0,_=tube(m,z);A=s['sites'][None].expand(B,-1)
  raw=decode(H0[:,-1],s['ext'])
  r=loc(m,static(wrist));w=decode(r,s['w']);u=decode(r,s['u'])
  alpha=warp(s['K'],r)
  # Orthogonal to the imperative path. The comparison and subsequent 5th generator run as usual.
  expect=(alpha@s['ref'].flatten(1)).reshape(B,32,256)
  h=fetch(H0[:,3],A);ref=s['ref'].mean(0)
  std=(s['ref']-ref).square().mean((0,2)).sqrt().clamp_min(1.e-6)
  score=(h-ref).square().mean(2).sqrt()/std
  anom=score.median(1).values[:,None]
  # Detect a discrepancy per site relative to clean person-independent initial trajectories.
  c=((score-1.1)/.75).clamp(0.,1.)[:,:,None]
  strength=.38+.62*c
  d=(expect-h)*strength
  norm=lambda v:v.square().mean((1,2)).sqrt()[:,None]
  def modify(x,addr):
   p,H,_=tube(m,z,Program(432+addr,x,torch.ones_like(addr,dtype=x.dtype)))
   return decode(H[:,-1],s['ext']),norm(p-f),H
  corrected,dp,Hp=modify(d,A)
  ideal=decode(H0[:,-1].scatter(1,A[:,:,None].expand(-1,-1,256),(alpha@s['clean'].flatten(1)).reshape(B,32,256)),s['ext'])
  log=dict(raw=raw,wrist=w,relative=u,protected=corrected,affinity=ideal,anomaly=anom/1000,injected=norm(d),effect=dp,final_H=norm(Hp[:,-1]-H0[:,-1]),strength=strength.mean(1))
  if ablate:
   for form,perturb,at in [('wrong',d,(A+53)%144),('shuffle',d.roll(12,1),A),('mean',(ref-h)*strength,A)]:
    v,change,_=modify(perturb,at);log[form]=v;log[form+'_effect']=change
  return dict(log=log,sites=A,delta=d)
if __name__=='__main__':
 for t in sys.argv[1:]:fitone(t)
