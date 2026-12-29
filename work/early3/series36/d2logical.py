from localstate import *
class Address(nn.Module):
 # Small permutation-equivariant Transformer encoder for a variable number of addresses.
 def __init__(self):
  super().__init__()
  self.start=nn.Linear(2,32)
  self.qkv=nn.Linear(32,96)
  self.ln1=nn.LayerNorm(32);self.proj=nn.Linear(32,32)
  self.ff=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
  self.scorer=nn.Linear(32,1)
 def forward(self,z,q):
  h=self.start(torch.stack([z,q],2))
  xx=self.qkv(self.ln1(h)).reshape(len(z),4,3,4,8).permute(2,0,3,1,4)
  v=F.scaled_dot_product_attention(*xx.unbind(0))
  h=h+self.proj(v.transpose(1,2).reshape(len(z),4,32))
  return self.scorer(h+self.ff(h)).squeeze(2)
def queries(n,s,odd):
 x=(torch.rand((n,3),generator=cg(s))>.5).float()*2-1
 return torch.cat([x,x.prod(1,keepdim=True)*(-1 if odd else 1)],1)
def train(s,m):
 h,p,_=testset('trainD',s);z=m.read(h)
 q=queries(len(z),42305,False)
 torch.manual_seed(s+440001);net=Address()
 opt=torch.optim.AdamW(net.parameters(),lr=.002)
 # Train on all rankings within an example, no test cases and even parity queries only.
 order=(q*p).argsort(1,descending=True)
 for t,ix in enumerate(torch.randint(len(z),(900,128),generator=cg(9911+s))):
  opt.zero_grad(set_to_none=True)
  if t==700:opt.param_groups[0]['lr']=.0004
  score=net(z[ix],q[ix]).gather(1,order[ix])
  loss=0.
  for i in range(3):loss=loss+torch.logsumexp(score[:,i:],1).mean()-score[:,i].mean()
  loss.backward();opt.step()
 torch.save(net.state_dict(),f'models/d2_{s}.pt')
 # Lloyd clustering only sees frozen 48D states. Give centres their empirical mean readout.
 centers=h[torch.randperm(len(h),generator=cg(813))[:128]]
 for _ in range(25):
  c=torch.cdist(h,centers).argmin(1)
  sums=torch.zeros_like(centers).index_add_(0,c,h);count=torch.bincount(c,minlength=128).float().unsqueeze(1)
  centers=torch.where(count>0,sums/count.clamp_min(1),centers)
 return net.eval(),centers
def run():
 rows=[];trace={}
 for s in S:
  m=Frozen(s);net,cc=train(s,m)
  h,p,v=testset('logical',s);z=m.read(h);n=len(z)
  order=sample_order(n,4255);turn=commands(n,45308,16)
  with torch.no_grad():
   for odd in [False,True]:
    q=queries(n,44000+odd,odd)
    tr=(p*q).argsort(1,descending=True)
    ctr=cc[torch.cdist(h,cc).argmin(1)]
    for name,score in [('fixed',torch.arange(4.,0,-1.).expand(n,4)),('random',torch.rand(n,4,generator=cg(226))),('cluster',m.read(ctr)*q),('transformer',net(z,q)),('sort',z*q),('oracle',p*q)]:
     rr=score.argsort(1,descending=True)
     for k in [1,2]:
      wanted=torch.zeros_like(z,dtype=torch.bool).scatter_(1,tr[:,:k],True)
      mask=torch.zeros_like(z,dtype=torch.bool).scatter_(1,rr[:,:k],True)
      x=m.write(h,torch.where(mask,-z,z),protect=True)
      e=evaluate(m,h,x,z,(p>0)^wanted,v,wanted,order,turn)
      hit=(wanted==mask).all(1)
      rows.append(dict(seed=s,query='odd' if odd else 'even',method=name,k=k,addr=float(hit.float().mean()),params=npar(net) if name=='transformer' else (cc.numel() if name=='cluster' else 0),**report(e)))
      trace[f'{s}_{int(odd)}_{name}_{k}']=torch.column_stack([e,hit.float()])
  print('logical done',s,flush=True)
 dump('summary/D2_logic_seed.csv',rows)
 g=grouped(rows,['query','method','k'],['addr','params']+list(report(e)))
 dump('summary/D2_logic.csv',g);atomicnp('raw/D2_logic.npz',**trace)
 for r in g:
  if r['query']=='odd':print(r['method'],r['k'],round(r['addr'],4),round(r['p'],4))
if __name__=='__main__':run()

