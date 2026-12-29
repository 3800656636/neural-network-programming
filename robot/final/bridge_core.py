"""Frozen one-camera predicate. No simulator imports or physical records.
The only live information reaching the protected condition is a fourth-round, 256D proposal.
A single reference history is fixed on the original fit split via interventions, not test scores.
"""
from holding import separate,traces,actions,bit,Program,getnet
from registry import *
from base import torch,np,digest,tensors
def forward(m,x,key,q=None):
 a=actions(x) if key=='tri' else x.new_zeros(len(x),3,4,7)
 p,h,g,s=m(x,a,q)
 return h,g[...,1]
def many(m,x,key):
 return tuple(torch.cat(z)for z in zip(*(forward(m,a,key)for a in x.split(7))))
def measure(h,g,key):
 if key=='tri':return .5-g[:,-1,91]
 return bit(h[:,-1],read(M/'cbind_cup.json')['neuron'])
def address(key):
 return 91 if key=='tri'else read(M/'cbind_cup.json')['neuron']['at'][0]
def intervene(m,x,key,ids,dv):
 site=ids.expand(len(x),-1)
 q=Program(site,dv,torch.ones_like(site,dtype=dv.dtype))
 h,g=forward(m,x,key,q)
 return measure(h,g,key)
def calibration(x,opening):
 y,sil,ratio=separate(x)
 y=torch.tensor(y,device=x.device).bool()
 if opening[y].median()<opening[~y].median():y=~y
 a,b=x[~y].mean(0),x[y].mean(0)
 d=(b-a)*.5
 return dict(mid=(a+b)*.5,diff=d,axis=d/d.square().sum().clamp_min(1.e-8),
             stats=dict(count=len(y),pos=int(y.sum()),pc=ratio,sil=sil,open=[float(opening[t].median())for t in [~y,y]])),y
def locate(features,obj):
 return ((features-obj['mid'])*obj['axis']).flatten(1).sum(1)
def novelty(h,u):
 # Use only the first four rounds when naming on the new scene.
 return (h[:,:4]-u[:,:4]).square().mean((1,2,3)).sqrt()
def build_target(m,x,xo,key):
 h,g=many(m,x,key);u,_=many(m,xo,key)
 dst,_=calibration(h[:,3],novelty(h,u))
 low,_=calibration(x[:,-1],(x-xo).square().mean((1,2,3)).sqrt())
 return dict(map=dst,visual=low,sha=digest(m))
@torch.inference_mode()
def source(m,key):
 x,_=traces('cup','fit');x,o=x[:,:3],x[:,4:]
 h,g=many(m,x,key);v,_=many(m,o,key)
 _,y=calibration(h[:,4],(h-v).square().mean((1,2,3)).sqrt())
 cal=build_target(m,x,o,key)
 j=address(key)
 ids=torch.tensor([432+j],device=x.device)[None]
 pre=h[:,3,j];two=torch.stack([pre[~y].mean(0),pre[y].mean(0)])
 mid=two.mean(0);diff=(two[1]-two[0])*.5
 def probe(c):
  ref=mid+c*diff
  return torch.cat([intervene(m,u,key,ids,(ref-pre[i:i+8])[:,None])for i,u in zip(range(0,len(x),8),x.split(8))])
 audit=[];best=None
 for scale in [1.,1.25,1.5,2.,3.,4.]:
  l,r=probe(-scale),probe(scale)
  val=torch.minimum(-l,r)
  idx=int(val.argmax());win=float(val[idx])
  audit.append(dict(scale=scale,both=int((val>0).sum()),balance=win,negative=float(l[idx]),positive=float(r[idx]),index=idx))
  if best is None or win>best[0]:best=win,idx,scale
  if win>0.06:break
 win,idx,scale=best
 anchor=x[idx:idx+1].clone()
 curve=[float(probe(s*scale)[idx])for s in [-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.]]
 # No logits, scores or task labels at deployment are used to change these settings.
 out=dict(anchor=anchor,pre=pre[idx].clone(),site=j,mid=mid,diff=diff,scale=scale,cal=cal,sha=digest(m))
 report=dict(model=key,history=idx,site=j,round=4,scale=scale,sign_margin=win,calibration=cal['map']['stats'],response=curve,strength=audit)
 print(key,report,flush=True)
 torch.save(out,M/f'bridge_{key}.pt');save(R/f'bridge_dev_{key}.json',report)
def getsource(m,key):
 f=torch.load(M/f'bridge_{key}.pt',map_location='cuda',weights_only=True)
 assert f['sha']==digest(m)
 return f
@torch.inference_mode()
def query(m,z,src,dst,key,extras=True):
 assert src['sha']==dst['sha']
 n=len(z);h,g=forward(m,z,key);s=src['site']
 r=locate(h[:,3],dst['map']).clamp(-1.4,1.4)
 raw=measure(h,g,key)
 base=src['anchor'].expand(n,-1,-1,-1)
 ids=torch.tensor([[s+432]],device=z.device)
 def project(u):return src['mid']+src['scale']*u[:,None]*src['diff']
 def evaluate(u,mode=None):
  addr=ids
  dest=project(u)
  if mode=='exposed':return intervene(m,z,key,ids,(dest-h[:,3,s])[:,None])
  v=dest-src['pre']
  if mode=='remote':addr=432+(addr+53)%144
  if mode=='rotate':v=v.roll(79,-1)
  return intervene(m,base,key,addr,v[:,None])
 a=evaluate(r);remote=evaluate(r,'remote')
 res=dict(protected=a,raw=raw,remote=remote,direct=r)
 if extras:
  unadapted=locate(h[:,3],src['cal']['map']).clamp(-1.4,1.4)
  res.update(reverse=evaluate(-r),rotate=evaluate(r,'rotate'),exposed=evaluate(r,'exposed'),noalign=evaluate(unadapted),
     visual=locate(z[:,-1],dst['visual']),intercept=evaluate(torch.zeros_like(r)),natural_step=unadapted,
     write_norm=(project(r)-src['pre']).norm(dim=-1))
 return {k:v.tolist()for k,v in res.items()}
if __name__=='__main__':
 import sys
 from real_bind import real_model
 for k in ('tri','C'):
  m=getnet('tri')if k=='tri'else real_model();source(m,k)
  del m;torch.cuda.empty_cache()

