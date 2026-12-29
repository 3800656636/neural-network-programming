# A1 holdout competition. Same command interfaces and data. 3-head would constrain widths, use 4.
import atrain
from atrain import *
class AttLayer(nn.Module):
 def __init__(self,d,mid):
  super().__init__();self.d=d
  self.qa=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d));self.proj=nn.Linear(d,d)
  self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,mid),nn.GELU(),nn.Linear(mid,d))
 def forward(self,h):
  b,n,d=h.shape
  q,k,v=self.qa(h).reshape(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
  h=h+self.proj(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,d))
  return h+self.mlp(h)
class Strong(nn.Module):
 def __init__(self,d,mid,tied=True):
  super().__init__();self.proj=nn.Linear(28,d)
  self.layers=nn.ModuleList([AttLayer(d,mid)for _ in range(1 if tied else 3)])
  self.final=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,8))
 def forward(self,x,c):
  h=self.proj(torch.cat([x,c[:,None].expand(-1,4,-1)],2))
  for j in range(3):h=self.layers[j%len(self.layers)](h)
  return self.final(h)
class Addressed(nn.Module):
 # More privileged baseline: the target and cyclic next ID are hard-wired, all dynamics learned.
 def __init__(self,mid):
  super().__init__();self.ff=nn.Sequential(nn.Linear(37,mid),nn.SiLU(),nn.Linear(mid,mid),nn.SiLU(),nn.Linear(mid,8))
 def forward(self,x,c):
  id=x[:,:,:4];cmd=c[:,:4,None]
  take=id@cmd;get=id@cmd.roll(1,1)
  body=x[:,:,4:]
  source=(get.transpose(1,2)@body).expand_as(body)
  z=torch.cat([body,source,take,c[:,None,4:].expand(-1,4,-1)],2)
  return self.ff(z)
import ring_plus
ablations={'erase':dict(interaction='erase')}
for label,options in {
 'noComp':{'comp':False},'noGate':{'gate':False},'noAddr':{'address':False},'noHist':{'history':False},
 'once':{'steps':1},'single':{'regs':1},'linear':{'layers':1},'noSkip':{'tied':False},
 'two':{'steps':2},'r4':{'regs':4},'lean':{'address':False,'gate':False,'comp':False,'layers':1,'steps':2},
 'lean2':{'address':False,'comp':False,'layers':1,'steps':2},
 'shared':{'mem':'shared'},'noProgram':{'interaction':'none'}
}.items():
 ablations['p_'+label]=dict({'interaction':'replace'},**options)
def abl(name):
 f=lambda m:ring_plus.Native(m,**ablations[name])
 with torch.random.fork_rng():
  lo=8;hi=640
  while lo<hi:
   mid=(lo+hi)//2
   if npar(f(mid))<BUDGET:lo=mid+1
   else:hi=mid
  w=min((lo,lo-1),key=lambda a:abs(npar(f(a))-BUDGET))
 return f(w)
def alt(name):
 if name in ablations:return abl(name)
 if name in ['tiedAtt','threeAtt','addressMLP']:
  f=lambda m:Addressed(m) if name=='addressMLP' else Strong(56 if name=='tiedAtt' else 32,m,name=='tiedAtt')
  with torch.random.fork_rng():
   lo=16;hi=320
   while lo<hi:
    i=(lo+hi)//2
    if npar(f(i))>=BUDGET:hi=i
    else:lo=i+1
   w=min((lo,lo-1),key=lambda a:abs(npar(f(a))-BUDGET))
  return f(w)
 return build(name)
atrain.build=alt
extra=['dim128','dim256','slot32','ticks16']
strong=['addressMLP','tiedAtt','threeAtt','transformer','full','state','dual','replace','r4','r16','L1']
def main():
 if 'extra'in sys.argv:run(steps=2400,subset=extra,device='cuda')
 if 'main'in sys.argv:run(tag='strongA',steps=2400,subset=strong,device='cuda',seeds=[4521,4522,4523,4524,4525])
 if 'abl'in sys.argv:run(tag='strongA',steps=2400,subset=list(ablations),device='cuda',seeds=[4521,4522,4523,4524,4525])
 if 'long'in sys.argv:run(tag='further',steps=6000,subset=['addressMLP','tiedAtt','threeAtt','state','full','replace'],device='cuda',seeds=[4521,4522,4523])
if __name__=='__main__':main()


