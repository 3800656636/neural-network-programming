"""Local inverse programming in the 4th native proposal field.
Sensitivities are learned on single-skill calibration scenes only. Inference uses
function calls, not gradients. No pretrained, NSM or controller weights change.
"""
from shield import *
def run_patch(m,z,sites,delta):
 q=Program(432+sites,delta,torch.ones_like(sites,dtype=delta.dtype))
 return tube(m,z,q)
def learn(t):
 m=getnet('k4'if t=='bowl'else 'tri')
 j=Junction(m,t);s=j.s;sites=s['sites']
 Z=sequences(t)[:40,0];v=[];h=[];f=[]
 for z in Z.split(8):
  idx=sites[None].expand(len(z),-1)
  # Local differential of the frozen comparison + 5th generator: gradients w.r.t.
  # throwaway input proposals only. Pretraining weights require no gradients.
  delta=torch.zeros(len(z),len(sites),256,device='cuda',requires_grad=True)
  p,H,g=run_patch(m,z,idx,delta);u=decode(H[:,-1],s['ext'])
  J=torch.stack([torch.autograd.grad(u[:,i].sum(),delta,retain_graph=(i==0))[0] for i in range(2)],1)
  v.append(J.detach());h.append(fetch(H[:,3],idx).detach());f.append(u.detach())
 J=torch.cat(v);V=torch.cat(h);F=torch.cat(f)
 Jm=J.mean(0);unit=Jm/Jm.flatten(1).norm(dim=1)[:,None,None]
 S=V.flatten(1).norm(dim=1).median()
 response=J.flatten(2)@unit.flatten(1).T
 W=V.std(0).square().mean().sqrt()
 print(t,'mean per 10% edit mm',response.mean(0).mul(S*100).round().tolist(),'scale4',float(S),'stdev',float(W),flush=True)
 torch.save(dict(sha=digest(m),sites=sites,basis=unit,length=S,spread=W,cal=F,reference=V.mean(0)),M/f'ops_{t}.pt')
def vec(t):return t.flatten(1).norm(dim=1)
def bounded(v,c):return v*(c/vec(v).clamp_min(1.e-9)).clamp_max(1).view(-1,*([1]*(v.ndim-1)))
class Repair(Junction):
 def __init__(self,m,t):
  super().__init__(m,t);self.b=torch.load(M/f'ops_{t}.pt',weights_only=True,map_location='cuda')
  assert self.b['sha']==self.s['sha']
 @torch.no_grad()
 def solve(self,z,wrist,ablations=True,source='joint'):
  s,b,m=self.s,self.b,self.m
  g=self.run(z,wrist)
  log=g['log'];A=g['sites'];ref=b['reference']
  B=len(z);initp,initH,_=tube(m,z);start=log['raw']
  # The two wrist estimators were fitted to independent tasks (future hand pose, relative translation).
  # External visual guidance remains on the clean-domain manifold where feasible.
  E=.5*(log['relative']+log['wrist'])
  if self.key=='pan':E=.6*start+.4*E
  if self.key=='bowl':E=.6*log['relative']+.4*log['wrist']
  if source=='prior':E=torch.zeros_like(E)
  if source=='sameview':
   # Confidence shrinkage with a training-only center, no wrist information in the target.
   rad=log['anomaly']*1000
   E=start*(2.1-rad).clamp(.05,1.)
  target=E.clamp(-.029,.029)
  d0=g['delta']*.22 if source=='joint'else torch.zeros_like(g['delta'])
  # Feedback is internal mismatch only. Obtain a two-dimensional response from finite differences.
  q=b['basis'];L=b['length']
  def calc(u,addr=A):
   p,h,G=run_patch(m,z,addr,u)
   return decode(h[:,-1],s['ext']),p,h
  d=d0;probe=.018*L
  dist=[]
  for r in range(3):
   est,p,H=calc(d)
   dist.append((target-est).norm(dim=-1))
   trials=d[:,None]+q[None]*probe
   _,V,_=run_patch(m,z.repeat_interleave(2,0),A.repeat_interleave(2,0),trials.flatten(0,1))
   delta=(decode(V[:,-1],s['ext']).reshape(B,2,2)-est[:,None])/probe
   # Two scalar directions and Tikhonov regularization. Guard the perturbation norm.
   eye=torch.eye(2,device=z.device)[None]
   gram=delta@delta.transpose(1,2)
   alpha=torch.linalg.solve(gram+eye*(.004*gram.diagonal(dim1=-2,dim2=-1).mean(1)[:,None,None]+1e-11),delta@(target-est).unsqueeze(-1))
   delta_h=torch.einsum('bd,dik->bik',alpha.squeeze(-1),q)
   d=bounded(d+.968*delta_h,.55*L)
  after,p,H=calc(d);dist.append((target-after).norm(dim=-1))
  log.update(edited=after,teacher=target,write_frac=(vec(d)/L)[:,None],change5=vec(H[:,-1]-initH[:,-1])[:,None],
             changeP=vec(initp-p)[:,None],residual=torch.stack(dist,1),g_diff=vec(d)[:,None],external=start)
  if ablations:
   for key,v,addr in [('misplaced',d,(A+53)%144),('shuffled',d.roll(11,1),A),('channel',d.roll(73,2),A),('flipped',-d,A)]:
    alt,pa,ha=calc(v,addr);log[key]=alt;log[key+'_dp']=vec(pa-initp)[:,None]
  return dict(log=log,delta=d,sites=A)
def verify(t):
 X=tensors(np.load(D/f'fresh_{t}.npz')['x']);m=getnet('k4'if t=='bowl'else 'tri')
 j=Repair(m,t);out=j.solve(X[:,:3],X[:,4]);r=out['log']
 print(t,'feedback abs mm',r['residual'].mean(0).mul(1000).round(decimals=2).tolist(),'budget avg/max',float(r['write_frac'].mean()),float(r['write_frac'].max()),'damage ctl',float((r['misplaced']-r['raw']).abs().mean()*1000),flush=True)
 print('forecast RMS',float(r['changeP'].mean()/np.sqrt(144*128)),flush=True)
 save(R/f'{t}_reconcile.json',{k:v.tolist()for k,v in r.items()})
if __name__=='__main__':
 for t in sys.argv[1:]:
  learn(t);verify(t)
