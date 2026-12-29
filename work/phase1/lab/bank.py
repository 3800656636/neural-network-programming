"""Frozen NSM skill compiler. Learned from anonymous single-skill prototypes.
Only the written model forecast is exposed to the selector. No donor state at inference.
"""
from extract import collect
from models import *
from align import TERMS,wordgraph
PHASE=[1,4,6]
def reference(key):
 # Shape [option,phase,4,7]. Option ordering is secret to the compiler at inference.
 return tensors(np.load(M/f'templates_{key}.npy')[:,PHASE])
def lexical(tag):
 return np.stack([wordgraph(TERMS[tag])]*len(PHASE))
def acts(a,u):
 z=a.clone();z[:,-1]=u
 return z
def repeat(x,k):return x.repeat_interleave(k,0)
def fetch(h,sel):
 return h.gather(1,sel[...,None].expand(-1,-1,h.shape[-1]))
def centered(m,x,a):
 p,h,*_=m(x,acts(a,0))
 return p[:,-1],h
class SkillFlow(nn.Module):
 # Straight conditional flow between neutral and program states on selected native addresses.
 def __init__(self,rank):
  super().__init__()
  self.register_buffer('rank',rank)
  dim=192
  self.code=nn.Sequential(nn.Linear(64+3,192),nn.SiLU(),nn.Linear(192,dim))
  self.input=nn.Linear(256*2+3,dim)
  self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(dim,6,512,dropout=0.,activation='gelu',batch_first=True,norm_first=True)for i in range(2)])
  self.out=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256))
 def velocity(self,H,d,tag,phase,t):
  code=self.code(torch.cat([tag.reshape(-1,64),F.one_hot(phase,len(PHASE)).float()],1))
  clock=torch.cat([t,torch.sin(t*torch.pi),torch.cos(t*torch.pi)],-1).expand(-1,H.shape[1],-1)
  return self.out(self.layers(self.input(torch.cat([H,d,clock],-1))+code[:,None]))*.4
 def solve(self,H,tag,phase,steps=3):
  state=torch.zeros_like(H)
  for i in range(steps):
   state=state+self.velocity(H,state,tag,phase,H.new_full((len(H),1,1),i/steps)).float()/steps
  return state
def select(h,D,w):
 # Source empirical conditional response energy per leaf. Never receives requested word.
 labels=assign(h,D)[:,-1]
 s=w.rank[labels]
 # Small deterministic spatial tiebreaker. No human address selection.
 return (s+torch.arange(144,device=s.device)[None]*1e-7).topk(32).indices
def apply(m,x,a,sel,delta,g=1.):
 return m(x,acts(a,0),Program(576+sel,delta,delta.new_full(sel.shape,g)))[0][:,-1]
@torch.no_grad()
def make_bank(key,m,d,w,vocab,n=960):
 X,A,I=collect('fit')
 t=reference(key);li=[];ti=time.time()
 # Every probe history is independent of the requested primitive. No combo sequences used.
 for start in range(0,n,12):
  idx=torch.randint(len(X),(12,),device='cuda')
  z=torch.randint(len(t),(12,),device='cuda');k=torch.randint(len(PHASE),(12,),device='cuda')
  x=X[idx,:3];a=A[idx]
  if start%24==0:
   a[:,:2]=0;a[:,:2,:,6]=-1
  p,h=centered(m,x,a)
  s=select(h,d,w)
  u=t[z,k];q,H,*_=m(x,acts(a,u))
  li.append((idx,a,z,k,s,fetch(h[:,-1],s),fetch(H[:,-1]-h[:,-1],s),q[:,-1],p))
 idx,A,z,k,S,H,Y,T,P=[torch.cat(x)for x in zip(*li)]
 return X,idx,A,z,k,S,H,Y,T,P
def train(key,nsteps=1450):
 torch.manual_seed(788)
 m=model(key);d=centers(key,m);sha=digest(m)
 v=read(M/f'align_{key}.json')
 w=SkillFlow(tensors(v['influence'][-1]['lift'])).cuda()
 vocab=tensors(v['nodes']);X,idx,A,z,k,S,H,Y,T,P=make_bank(key,m,d,w,vocab)
 print('trained on local probes',key,H.shape,len(X),'weights',sum(p.numel()for p in w.parameters()),'delta rms',Y.square().mean().sqrt().item(),flush=True)
 opt=torch.optim.AdamW(w.parameters(),lr=.00065,fused=True)
 sche=torch.optim.lr_scheduler.OneCycleLR(opt,.00065,total_steps=nsteps,pct_start=.1)
 den=Y.square().mean().clamp_min(1.e-7);qden=(P-T).square().mean().clamp_min(1.e-7);log=[];t0=time.time()
 for j in range(nsteps):
  ii=torch.randint(len(k),(20 if j<850 else 12,),device='cuda')
  tag=vocab[z[ii]];phase=k[ii];target=Y[ii];base=H[ii]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   t=torch.rand((len(ii),1,1),device='cuda')
   speed=w.velocity(base,t*target,tag,phase,t)
   match=(speed.float()-target).square().mean()/den
   if j>=850:
    delta=w.solve(base,tag,phase,steps=2)
    # Learn to compensate for the action bypass while keeping frozen NSM unchanged.
    pred=apply(m,X[idx[ii],:3],A[ii],S[ii],delta)
    loss=(pred-T[ii]).square().mean()/qden+.12*match
   else:loss=match
  loss.backward();nn.utils.clip_grad_norm_(w.parameters(),1.)
  opt.step();sche.step()
  if j==0 or (j+1)%100==0 or j+1==nsteps:
   row=dict(step=j+1,objective=loss.item(),fm=match.item(),sec=round(time.time()-t0,2));log.append(row);print(key,row,flush=True)
 assert sha==digest(m)
 torch.save(dict(parent=sha,net=w.state_dict(),phases=PHASE),M/f'flow_{key}.pt')
 dump(R/f'flow_{key}.json',log)
def load_bank(key):
 m=model(key);D=centers(key,m)
 d=torch.load(M/f'flow_{key}.pt',map_location='cuda',weights_only=True)
 assert d['parent']==digest(m)
 w=SkillFlow(d['net']['rank']).cuda().requires_grad_(False).eval()
 w.load_state_dict(d['net'])
 return m,w,D,reference(key)
def emit(m,w,D,x,a,tags,mode='write',gain=1.,steps=3):
 # Tags [batch,8,8]. No access to the bank or option IDs.
 p,h=centered(m,x,a)
 s=select(h,D,w)
 K=len(PHASE);phase=torch.arange(K,device=x.device).repeat(len(x))
 base=repeat(fetch(h[:,-1],s),K)
 delta=w.solve(base,repeat(tags,K),phase,steps)
 addr=repeat(s,K)
 if mode=='wrong':addr=(addr+53)%144
 if mode=='scramble':delta=delta.roll(12,1)
 if mode=='off':gain=0.
 out=apply(m,repeat(x,K),repeat(a,K),addr,delta,gain)
 return out.reshape(len(x),K,144,128),p,s
def candidates(m,x,a,t):
 # Candidate generation sees no tags and never sees edited proposals.
 total=len(t)*len(PHASE)
 p=m(repeat(x,total),acts(repeat(a,total),t.repeat(len(x),1,1,1).flatten(0,1)))[0][:,-1]
 return p.reshape(len(x),len(t),len(PHASE),144,128)
def decide(cand,goal,rest):
 # Give no-op a genuine candidate. Decoder has no command, cluster labels or addresses.
 bank=torch.cat((cand,rest[:,None,None].expand(-1,1,len(PHASE),-1,-1)),1)
 cost=(bank-goal[:,None]).square().mean((2,3,4))
 return cost.argmin(1),cost
@torch.inference_mode()
def test(key):
 m,w,D,t=load_bank(key)
 v=read(M/f'align_{key}.json')
 # Hold-out diagnostic only, do not update labels on this split.
 X,A,I=collect('audit')
 T=tensors(np.stack([wordgraph(TERMS[name])for name in v['proposals']]))
 out={}
 for mode in ['write','wrong','off','scramble']:
  rows=[];frac=[]
  for x,a in zip(X[:,:3].split(6),A.split(6)):
   c=candidates(m,x,a,t);labs=torch.arange(2,device=x.device).repeat(len(x))
   g,r,s=emit(m,w,D,repeat(x,2),repeat(a,2),T[labs],mode)
   y,cost=decide(repeat(c,2),g,r);target=c.flatten(0,1)
   rows.append(y.reshape(-1,2).cpu().numpy());frac.append(torch.stack([(g-target).square().mean((1,2,3)),(r[:,None]-target).square().mean((1,2,3))],1).cpu().numpy())
  y=np.concatenate(rows);diff=np.concatenate(frac).mean(0)
  out[mode]=dict(n=y.size,correct=int((y==np.arange(2)).sum()),noop=int((y==2).sum()),improvement=1-float(diff[0]/diff[1]))
  print(key,mode,out[mode],flush=True)
 dump(R/f'flow_test_{key}.json',out)
if __name__=='__main__':
 import sys
 for key in sys.argv[1]:
  if 'test'not in sys.argv:train(key)
  test(key)

