import torch,numpy as np,time,sys
torch.set_float32_matmul_precision('highest')
torch.set_num_threads(3)
t0=time.time()
def norm(d,mode):
 n=d.shape[1];off=~torch.eye(n,dtype=torch.bool,device=d.device)
 w=d[:,off];mu=w.mean(-1)[:,None,None];sd=w.std(-1,unbiased=False)[:,None,None]
 return ((mu-d)/(mu if mode=='dist' else sd))*off
def ordering(a,passid):
 q=a.cpu().numpy()
 perm=[]
 for g in q:
  i,j=np.unravel_index(np.argmax(np.triu(g,1)),g.shape)
  take=[i,j]
  if passid>0:
   t=np.argsort(-np.triu(g,1).ravel())[passid]
   take=list(np.unravel_index(t,g.shape))
  while len(take)<len(g):
   rank=(g[take]**2).sum(0)
   rank[take]=-np.inf
   take.append(int(rank.argmax()))
  perm.append(take)
 return torch.tensor(np.array(perm),device=a.device)
def beam(a,b,rho,k,passid):
 n,m,l=a.shape[0],a.shape[1],b.shape[1];z=torch.arange(n,device=a.device)
 p=ordering(a,passid);ap=a[z[:,None,None],p[:,:,None],p[:,None,:]]
 paths=torch.arange(l,device=a.device)[None,:,None].expand(n,-1,1)
 prev=0
 for j in range(1,m):
  h=paths.size(1)
  v=prev if j>1 else 0
  for r in range(j):
   edge=b[z[:,None],paths[:,:,r]]
   v=torch.addcmul(v+edge*(2*ap[:,j,r,None,None]),edge,edge,value=-rho)
  v.scatter_(2,paths,-torch.inf)
  val,ind=v.view(n,-1).topk(k,1)
  paths=torch.cat([paths[z[:,None],ind//l],(ind%l)[:,:,None]],2)
  prev=val[:,:,None]
 return paths.gather(2,p.argsort(1)[:,None,:].expand(-1,k,-1))
def obj(a,b,p,rho):
 z=torch.arange(len(a),device=a.device)
 g=b[z[:,None,None,None],p[:,:,:,None],p[:,:,None,:]]
 return (g*(2*a[:,None]-rho*g)).sum((-1,-2))
def improve(a,b,p,rho):
 n,h,m=p.shape;l=b.shape[1]
 z=torch.arange(n,device=a.device);rows=z[:,None];p=p.clone()
 init=obj(a,b,p,rho)
 # For each replacement, compare every legal word to the incumbent.
 batch=b[z[:,None,None],p]
 adj=2*a
 for it in range(9):
  for j in torch.randperm(m).tolist():
   batch[:,:,j]=0
   v=torch.bmm(adj[:,j:j+1,:].expand(n,h,m).reshape(n*h,1,m),batch.view(n*h,m,l)).view(n,h,l)-rho*batch.square().sum(2)
   old=p[:,:,j:j+1]
   keep=v.gather(2,old)
   v.scatter_(2,p,-torch.inf);v.scatter_(2,old,keep+1.e-6)
   winner=v.argmax(-1)
   p[:,:,j]=winner;batch[:,:,j]=b[rows,winner]
 score=obj(a,b,p,rho)
 assert (score>init-.01).all()
 return p[rows,score.argsort(1,descending=True)],score.max(1).values
def solve(a0,b0,mode,width=512):
 a=norm(a0,mode);b=norm(b0,mode);rho=1. if mode=='dist'else .7
 n,m,l=len(a),a.shape[1],b.shape[1]
 start=torch.rand(n,64,l,device=a.device).argsort(2)[:,:,:m]
 local=improve(a,b,start,rho)[0][:,0]
 beams=[beam(a,b,rho,width,j) for j in [0,1,2,3]]
 elite=torch.cat([x[:,:16]for x in beams],1)
 best=improve(a,b,elite,rho)[0]
 return {'local':local,'beam':beams[0][:,0],'refine':best[:,0],'pool':best[:,:12]}
if __name__=='__main__':
 f=np.load('graphs.npz');N=int(sys.argv[1])if len(sys.argv)>1 else len(f['A'])
 A=torch.tensor(f['A'][:N],device='cuda');B=torch.tensor(f['B'][:N],device='cuda')
 torch.manual_seed(521)
 ans={}
 for mode in ['dist','corr']:
  for i in range(0,N,6):
   out=solve(A[i:i+6],B[i:i+6],mode)
   for k,x in out.items():ans.setdefault(mode+'_'+k,[]).append(x.cpu().numpy())
   if i%24==0:print(mode,i,round(time.time()-t0,1),flush=True)
 np.savez('locked%d.npz'%N,**{k:np.concatenate(v) for k,v in ans.items()})
 print('done',round(time.time()-t0,1))
