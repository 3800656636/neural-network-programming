"""Flow matching from old native drafts to a new environment. No paired observations."""
from ftx_collect import *
from scipy.optimize import linear_sum_assignment
from stats36 import write
def probes():
 stats=json.load(open(P/'run/split.json'));mu,sd=T(stats['train_mean']),T(stats['train_std'])
 phi=torch.arange(8,device='cuda')*np.pi/4
 vec=torch.stack([phi.cos(),phi.sin()],1)
 u=torch.cat([vec*.155,vec*.29],0)
 return ((u-mu)/sd).repeat(1,3)
def samples(src):
 if src:
  ds=[np.load('data/pushZ/0_%04d.npz'%k)for k in [0,16,32]]
  return T(np.concatenate([d['z']for d in ds])),T(np.concatenate([d['a'][:,0,:3]for d in ds]))
 ds=[np.load(out/f'd{k}.npz')for k in (0,8,16)]
 return T(np.concatenate([d['z'][1]for d in ds])),T(np.concatenate([d['a'][::8,:3]for d in ds]))
def collect(net,src):
 z,a=samples(src);u=probes()
 batch=[]
 for i in range(0,len(z),4):
  h=z[i:i+4].repeat_interleave(16,0)
  cmd=torch.cat([a[i:i+4].repeat_interleave(16,0),u.repeat(4,1)[:,None,:]],1)
  batch.append(run(net,h,cmd)[1])
 x=torch.cat(batch).reshape(len(z),16,5,64,120)
 return x,a
def norm(x):
 return torch.nn.functional.normalize(x.flatten(1),dim=1)
def graph(x):
 # Nodes are responses at each round/slot to 16 common probes. Per-site edge lengths
 # and correlations between all slot responses, independent of any spatial truth mask.
 d=x-x.mean(1,keepdim=True)
 h=d.permute(0,2,3,1,4).contiguous()
 gram=h@h.transpose(-2,-1)/120
 g=gram.diagonal(dim1=-2,dim2=-1)
 dist=(g[...,None]+g[...,None,:]-2*gram).clamp_min(0).sqrt()
 H=h.flatten(3)
 H=H/H.norm(dim=-1,keepdim=True).clamp_min(.01)
 return torch.cat([norm(dist-dist.mean(0)),norm(H@H.transpose(-2,-1)-(H@H.transpose(-2,-1)).mean(0))],1)/np.sqrt(2)
def bridge(x,y):
 # x and y are aligned, separately centered rows. Every conditional path has constant
 # target velocity y-x. Fit the linear velocity v_t=xt @ W_t by regularized least squares.
 # Use 40 midpoint steps on the induced linear ODE, including a small ridge for tiny modes.
 n=len(x)
 xx=x.T@x/n;yy=y.T@y/n;xy=x.T@y/n
 eye=torch.eye(120,device=x.device,dtype=x.dtype)
 reg=.001*(xx.trace()+yy.trace())/240
 U=eye
 for j in range(40):
  t=(j+.5)/40
  S=(1-t)**2*xx+t*t*yy+t*(1-t)*(xy+xy.T)
  R=(1-t)*(xy-xx)+t*(yy-xy.T)
  W=torch.linalg.solve(S+reg*eye,R)
  U=U@torch.linalg.solve(eye-W/80,eye+W/80)
 return U
@torch.inference_mode()
def fit():
 net=load()[-1];x,a=collect(net,True);y,b=collect(net,False)
 print(x.shape,y.shape,flush=True)
 G=graph(x)@graph(y).T
 A=norm(a)@norm(b).T
 score=(G+A)/2
 i,j=linear_sum_assignment(-ar(score).repeat(2,axis=1));j=j//2
 print('matched graph/history vs random',float(G[i,j].mean()),float(A[i,j].mean()),float(G.mean()),float(A.mean()),flush=True)
 write(out/'pairs.csv',[dict(white=int(k),checks=int(l),graph=float(G[k,l]),action=float(A[k,l]))for k,l in zip(i,j)])
 mx=x.mean((0,1));my=y.mean((0,1));x-=mx;y-=my
 flows=[];shuf=[]
 for k in range(5):
  xx=x[:,:,k].reshape(-1,120).double()
  yy=y[L(j),:,k].reshape(-1,120).double()
  f=bridge(xx,yy)
  # Break the correspondence of source and target responses, keeping marginal clouds.
  random=bridge(xx,yy[torch.randperm(len(xx),generator=torch.Generator().manual_seed(504+k))])
  print(k,'condition',float(torch.linalg.cond(f)),'residual',float((xx@f-yy).norm()/yy.norm()),flush=True)
  flows.append(f);shuf.append(random)
 F=torch.stack(flows);Q=torch.stack(shuf)
 np.savez(out/'flow.npz',mx=ar(mx),my=ar(my),forward=ar(F),back=ar(F.inverse()),shuf=ar(Q),backsh=ar(Q.inverse()),match=j,graph=ar(G),action=ar(A))
if __name__=='__main__':fit()
