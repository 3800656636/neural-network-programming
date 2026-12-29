from scale import *
torch.set_num_threads(1)
NEW=[8811,8812,8813]
def command(v,op,breadth):
 # Rotate each of the affected vectors about the same angle. Only the first subject supplies the relative frame.
 j=op//3;typ=op%3;n=torch.arange(len(op),device='cuda')
 ang=torch.where(typ==2,.65+.85*v[n,(j+1)%4,0],torch.where(typ==0,math.pi/2,-math.pi/2))
 c=ang.cos()[:,None];s=ang.sin()[:,None]
 x,y=v.unbind(-1)
 mask=(torch.arange(4,device='cuda')[None]-j[:,None])%4<breadth
 ans=torch.where(mask[:,:,None],torch.stack([x*c-y*s,y*c+x*s],2),v)
 return ans
def scenario(n,k,seed,L,ex=False):
 v=draw(n,seed,ex);a=torch.randint(12,(L,n),device='cuda',generator=G(seed+1))
 st=v;out=[]
 for op in a:
  st=command(st,op,k);out.append(st)
 return sensor(v),a,[None]*L,torch.stack(out)
def testenv(k):
 a=scenario(4096,k,9482156,32)
 b=scenario(4096,k,9482176,32,True)
 if k==1:
  for p,ref in zip(a,truth(4096,9482156,32)):
   if torch.is_tensor(p):torch.testing.assert_close(p,ref)
 return a,b
@torch.no_grad()
def planes(x,y,a):
 t=[];rank=[]
 for j in range(12):
  samp=(y-x)[a==j][:512].double()
  s,V=torch.linalg.svd(samp,full_matrices=False)[1:]
  t.append(V.float());rank.append(int(((s*s).cumsum(0)<.999*(s*s).sum()).sum())+1)
 return torch.stack(t),rank
class Window(nn.Module):
 def __init__(self,f,k,mat,rank):
  super().__init__()
  self.mode=k;self.w=width(f-(192*rank//2 if k in ['auto','fixed']else 0),116 if k!='plain' else 20,rank)
  self.core=Tower(116 if k!='plain' else 20,self.w,rank)
  if k in ['auto','fixed']:self.register_buffer('plane',mat[:,:rank].contiguous())
 def forward(self,x,a,arg=None):
  q=EYE[a]
  h=[x,q]
  if self.mode!='plain':h.append((q[:,:,None]*x[:,None]).flatten(1))
  z=self.core(torch.cat(h,1))
  if self.mode in ('auto','fixed'):z=(z[:,None]@self.plane[a])[:,0]
  return x+z
def score(net,k,panel,frame):
 x,op,args,tgt=panel;ys=[]
 for a in op:
  x=torch.cat([net(x[i:i+2048],a[i:i+2048])for i in range(0,len(x),2048)])
  ys.append((x@Q.T).view(-1,4,2))
 errs=(torch.stack(ys)-tgt).norm(dim=-1)
 # Any output at one step confined to the fixed plane has global error at least the orthogonal projection residual. max body norm >= global norm / 2.
 x=panel[0];v=sensor(tgt[0])-x;u=frame[op[0],:2]
 rem=v-(((v[:,None]@u.transpose(1,2))@u)[:,0])
 return errs.amax(2),rem.norm(dim=1)*.5
def fitrank(size,k,mode,s):
 fp=Path(f'raw/rankG/{k}_{size}_{mode}_{s}')
 fp.parent.mkdir(exist_ok=True)
 if fp.with_suffix('.json').exists():return
 torch.manual_seed(251780+s)
 x,op,_,tgt=scenario(131072,k,648533+s,1)
 a=op[0];y=sensor(tgt[0]);mat,ranks=planes(x,y,a)
 rank=2 if mode=='fixed'else (max(ranks)if mode=='auto' else 8)
 net=Window(size,mode,mat,rank).cuda();tic=time.time()
 def loss(ix):return (net(x[ix],a[ix])-y[ix]).square().mean()
 val=graphlearn(net,loss,1536,512,len(a),812317+s,.0028*min(1,(160/max(net.w,180))**.85),clip=1.)
 sec=time.time()-tic
 stats=dict(breadth=k,size=size,mode=mode,seed=s,rank=rank,minRank=min(ranks),maxRank=max(ranks),params=npar(net)+sum(x.numel()for x in net.buffers()),seconds=sec,loss=val)
 raw={}
 with torch.no_grad():
  for name,panel in zip(['in','out'],testenv(k)):
   e,lo=score(net,k,panel,mat)
   assert torch.isfinite(e).all()
   if mode=='fixed':assert (e[0]>=lo-1.e-5).all()
   raw[name]=e;raw[name+'_lower']=lo;stats[name+'PlaneCeiling']=float((lo<=.10).float().mean())
   for n in [1,4,8,16,32]:
    stats[name+str(n)]=float((e[:n].amax(0)<=.10).float().mean())
 atomicnp(fp.with_suffix('.npz'),**raw);jdump(fp.with_suffix('.json'),stats)
 print(k,size,mode,s,rank,round(stats['in16'],4),round(stats['out16'],4),round(sec,1),flush=True)
def main():
 for k in [2,4,1]:
  for size in [100000,1000000]:
   for s in NEW:
    for mode in ['fixed','auto','gated','plain']:
     fitrank(size,k,mode,s)
if __name__=='__main__':main()

