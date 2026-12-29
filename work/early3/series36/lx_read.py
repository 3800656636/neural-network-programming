from lx_native import *
from lx_graph import getidx
from base36 import graphlearn
from torch import nn
import torch.nn.functional as F
class Reader(nn.Module):
 def __init__(self,W,post,avg):
  super().__init__()
  self.register_buffer("word",W[:21])
  self.register_buffer('sigma',avg)
  q=post.clamp_min(1e-12).log()
  self.register_buffer('coef',F.normalize(q-q.mean(-1,keepdim=True)))
  self.proj=nn.Linear(post.size(-1)+25,96)
  self.context=nn.TransformerEncoderLayer(96,4,192,0.,batch_first=True,norm_first=True)
  self.text=nn.Linear(200,96)
  self.end=nn.LayerNorm(96)
 def forward(self,H):
  x=H.sqrt()
  x=(x-x.mean(1,keepdim=True))/self.sigma
  prior=x@self.coef.T
  h=self.end(self.context(self.proj(torch.cat([x,prior],-1))))
  return h@self.text(self.word).T+.12*prior[:,:,:21],prior[:,:,:21]
def hist(s,k,n):
 ix=getidx(s,k).reshape(128,-1)
 h=np.zeros((128,n+1),'f');np.add.at(h,(np.arange(128)[:,None],ix),1)
 return h[:,:n]
def fit(s):
 f=np.load(o/f'graph{s}.npz');post=T(np.load(o/f'bridge{s}.npz')['post'])
 W=T(f['word']);y=T(f['Y']).view(-1,16,21)
 xx=T(np.vstack([f['hist']]+[hist(s,k,post.size(-1))for k in range(512,896,8)])).view(-1,16,post.size(-1))
 out={}
 for coarse in [False,True]:
  torch.manual_seed(7301)
  if coarse:
   A=F.one_hot(L(np.unique(f['roots'],return_inverse=True)[1])).float()
   x=xx@A;p=post@A
  else:x=xx;p=post
  t=x[:256].sqrt();scale=(t-t.mean(1,keepdim=True)).square().mean((0,1)).sqrt().clamp_min(.1)
  m=Reader(W,p,scale).cuda()
  def loss(i):return (m(x[i])[0]-y[i]).square().mean()
  graphlearn(m,loss,850,16,256,7301,.0015,.002,cb=lambda j,l:print(s,coarse,j,float(l),flush=True),checkpoints=(50,850))
  m.eval()
  with torch.no_grad():
   a,b=m(x[256:]);out['coarse' if coarse else 'score']=ar(a)
   if not coarse:
    out['graph']=ar(b)
    torch.save(m.state_dict(),o/f'reader{s}.pt')
 out['old']=np.concatenate([parts(k)['read'][s]for k in range(512,896,8)]).reshape(-1,16,7)
 np.savez(o/f'scores{s}.npz',**out)
if __name__=='__main__':
 for s in [0,1]:fit(s)

