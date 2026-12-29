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
class DirectWriter(nn.Module):
 # Straight conditional flow between neutral and program states on selected native addresses.
 def __init__(self,rank):
  super().__init__()
  self.register_buffer('rank',rank)
  dim=192
  self.code=nn.Sequential(nn.Linear(64+3,192),nn.SiLU(),nn.Linear(192,dim))
  self.input=nn.Linear(256,dim)
  self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(dim,6,512,dropout=0.,activation='gelu',batch_first=True,norm_first=True)for i in range(2)])
  self.out=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256))
 def solve(self,H,tag,phase,steps=None):
  code=self.code(torch.cat([tag.reshape(-1,64),F.one_hot(phase,len(PHASE)).float()],1))
  return self.out(self.layers(self.input(H)+code[:,None])).float()*.4
def select(h,D,w):
 # Source empirical conditional response energy per leaf. Never receives requested word.
 labels=assign(h,D)[:,-1]
 s=w.rank[labels]
 # Small deterministic spatial tiebreaker. No human address selection.
 return (s+torch.arange(144,device=s.device)[None]*1e-7).topk(32).indices
def apply(m,x,a,sel,delta,g=1.):
 return m(x,acts(a,0),Program(576+sel,delta,delta.new_full(sel.shape,g)))[0][:,-1]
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
