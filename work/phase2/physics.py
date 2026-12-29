"""Independent self-supervised physics experiment. No simulator queries inside learned programs.
Planar uniform rectangular body hinged about its lower right corner. Angles are
clockwise, θ=0 upright. Horizontal force F at (-w,a*h) travels with that material
point for a prescribed time. Viscous drag torque is -b*I*omega. Perfectly inelastic
end stops at 0 and pi/2; no sliding, grip or rigid body interactions. We forecast
top right marker position relative to the pivot in units of height (x,y) at 20 Hz.
The obstacle is a nonreactive tripwire; collision means first touch only.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
import torch, json, time, hashlib, copy
import numpy as np
from torch import nn
from pathlib import Path
torch.set_num_threads(3)
D=Path('out/physics')
D.mkdir(exist_ok=True,parents=True)
G=9.81
T=30
K=24
R=64
N=384
SEED=90436
device='cuda' if torch.cuda.is_available() else 'cpu'
def save(name,x):
 (D/name).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.tolist()))
def digest(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,**arrays):
 np.savez_compressed(D/name,**arrays)
 return digest(D/name)
def objects(n,rng):
 h=rng.uniform(.12,.47,n)
 return np.stack([rng.uniform(.4,2.,n),h,h*rng.uniform(.25,.85,n),
                  rng.uniform(.50,.98,n),rng.uniform(.1,3,n),rng.integers(10,46,n)*.005],1)
def stimulus(b,ratio):
 return np.column_stack([b,ratio*G*b[:,0]])
def sim(r,sub=10):
 mass,h,w,a,b,dur,F=r.T
 moment=mass*(h*h+w*w)/3
 # Acceleration = P*sin(theta) + Q*cos(theta) - b*omega
 p=mass*G*.5*h/moment
 q=-mass*G*.5*w/moment
 pf=p+F*w/moment
 qf=q+F*a*h/moment
 dt=.05/sub
 count=np.rint(dur/dt).astype(int)
 t=np.zeros(len(r))
 v=t.copy()
 peak=t.copy()
 path=[]
 for i in range(T*sub):
  P=np.where(i<count,pf,p)
  Q=np.where(i<count,qf,q)
  def acc(t,v):return P*np.sin(t)+Q*np.cos(t)-b*v
  k1=acc(t,v);v2=v+.5*dt*k1
  k2=acc(t+.5*dt*v,v2);v3=v+.5*dt*k2
  k3=acc(t+.5*dt*v2,v3);v4=v+dt*k3
  k4=acc(t+dt*v3,v4)
  t=np.clip(t+dt/6*(v+2*v2+2*v3+v4),0,np.pi*.5)
  v=np.where((t>0)&(t<np.pi*.5),v+dt/6*(k1+2*k2+2*k3+k4),0.)
  peak=np.maximum(peak,t)
  if (i+1)%sub==0:path.append(np.stack([np.sin(t),np.cos(t)],1))
 return np.stack(path,1).astype('f'),t>=np.pi*.5-1e-9,np.sin(peak)
class Branches(nn.Module):
 # Every scalar unit has a private upstream subgraph. This intentional sparsity
 # permits exact copying, it does not imply arbitrary dense models decompose so.
 def __init__(self):
  super().__init__()
  self.ws=nn.ParameterList()
  self.bs=nn.ParameterList()
  for d,o in [(7,R),(R,R),(R,32),(32,1)]:
   self.ws.append(nn.Parameter(torch.randn(K,d,o)*(1.8/d)**.5))
   self.bs.append(nn.Parameter(torch.zeros(K,1,o)))
  self.head=nn.Linear(K,2*T)
 def forward(self,x):
  a=x[None].expand(K,-1,-1)
  for i,(w,b) in enumerate(zip(self.ws,self.bs)):
   a=torch.bmm(a,w)+b
   a=torch.tanh(a) if i==3 else torch.nn.functional.silu(a)
  z=a[:,:,0].T
  return z,self.head(z).view(-1,T,2)
 def isolate(self,j):
  layers=[]
  for i,(w,b) in enumerate(zip(self.ws,self.bs)):
   a=nn.Linear(w.size(1),w.size(2))
   a.load_state_dict({'weight':w[j].T.cpu(),'bias':b[j,0].cpu()})
   layers.extend([a,nn.Tanh() if i==3 else nn.SiLU()])
  return nn.Sequential(*layers).to(device).eval()
def stats(p,y):
 t=int(y.sum());n=len(y)-t
 return dict(count=len(y),positives=t,correct=int((p==y).sum()),accuracy=float((p==y).mean()),
             tp=int((p&y).sum()),tn=int((~p&~y).sum()),
             balanced_accuracy=float(.5*(p[y].mean()+1-p[~y].mean())) if t and n else None)
def program(body,fn,iterations):
 # One fixed bracket and fixed query budget for all learned methods.
 lo=np.zeros(len(body));hi=lo+6
 def call(ratio):return fn(stimulus(body,ratio))
 left=call(lo);right=call(hi)
 for _ in range(iterations):
  mid=(lo+hi)*.5
  mask=call(mid)
  hi=np.where(mask,mid,hi);lo=np.where(mask,lo,mid)
 return hi,~left&right
def drift(x):
 return ((~x[:,1:])&x[:,:-1]).any(1)
def lock(code,d):
 d.update(script_sha256=digest(Path(__file__)),seed=SEED)
 save(code+'.json',d)
def main():
 t0=time.monotonic()
 torch.manual_seed(SEED)
 torch.backends.cuda.matmul.allow_tf32=False
 def generate(seed,n):
  rng=np.random.default_rng(seed)
  b=objects(n,rng)
  return stimulus(b,np.exp(rng.uniform(np.log(.075),np.log(6.),n)))
 fit=generate(SEED,49152)
 cal=generate(SEED+1,4096)
 rng=np.random.default_rng(SEED+2)
 body=objects(N,rng)
 pair=np.sort(np.exp(rng.uniform(np.log(.13),np.log(2.7),(N,2))),1)
 obs=rng.uniform(.05,.40,N)
 grid=np.linspace(0.,6.,97)
 s=dump('design.npz',train=fit,calibration=cal,body=body,pair=pair,obstacle=obs,grid=grid)
 lock('design',dict(design_sha256=s,protocol='Fixed 4800 updates. PC two-means on calibration latent units. Orient by fitted terminal horizontal displacement. Select largest signed terminal effect. Evaluate two actions and 97-point monotonicity per body. Bisection at 12 queries plus two brackets. Physical reference audited at doubled timestep resolution.'))
 print('design',s,device,flush=True)
 # 7 continuous inputs. Log transform is fixed before training, with zero-force handling.
 mu=np.log(fit+1e-3).mean(0)
 sd=np.log(fit+1e-3).std(0)
 def x(r):return torch.as_tensor((np.log(r+1e-3)-mu)/sd,device=device,dtype=torch.float)
 xt=x(fit)
 yt=torch.as_tensor(sim(fit)[0],device=device)
 print('fit RK4',time.monotonic()-t0,flush=True)
 net=Branches().to(device)
 opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,4800,eta_min=.00012)
 losses=[]
 for i in range(4800):
  j=torch.randint(len(fit),(384,),device=device)
  loss=(net(xt[j])[1]-yt[j]).square().mean()
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.step();sched.step()
  if (i+1)%600==0:
   losses.append(loss.item())
   print('fit',i+1,losses[-1],round(time.monotonic()-t0,1),flush=True)
 net.eval().requires_grad_(False)
 torch.save(net.state_dict(),D/'forecast.pt')
 with torch.inference_mode():
  z,y=net(x(cal))
  Z=z.cpu().numpy()
  score=(Z-Z.mean(0))@np.linalg.svd(Z-Z.mean(0),full_matrices=False)[2][0]
  cut=np.median(score)
  for _ in range(30):
   u=score>cut
   cut=.5*(score[u].mean()+score[~u].mean())
  if y[u,-1,0].mean()<y[~u,-1,0].mean():u=~u
  endpoints=np.stack([Z[~u].mean(0),Z[u].mean(0)])
  effect=(endpoints[1]-endpoints[0])*net.head.weight[-2].cpu().numpy()
  j=int(effect.argmax())
  other=int((j+11)%K)
  sign=float(np.sign(endpoints[1,j]-endpoints[0,j]))
  midpoint=float(endpoints[:,j].mean())
  assert sign!=0
  isolated=net.isolate(j)
  torch.save(dict(weights=isolated.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd),
                  sign=sign,threshold=midpoint),D/'will_tip.pt')
  lock('discovery',dict(calibration_positive_fraction=u.mean(),site=j,wrong_site=other,
      centroids=endpoints,contribution_x=effect,sign=sign,threshold=midpoint,
      weights_sha256=digest(D/'forecast.pt'),standalone_sha256=digest(D/'will_tip.pt')))
  def native(r):return ((isolated(x(r))[:,0]-midpoint)*sign>0).cpu().numpy()
  def rollout(r):return (net(x(r))[1][:,-1,0]>.5).cpu().numpy()
  def analytic(r,impulse):
   m,h,w,a,_,tau,f=r.T
   threshold=.5*m*G*w
   if impulse:
    moment=m*(w*w+h*h)/3
    threshold=threshold+np.sqrt(moment*m*G*(np.hypot(w,h)-h))/tau
   return f*a*h>threshold
  def approx(r):return analytic(r,True)
  def static(r):return analytic(r,False)
  methods=dict(native=native,forecast=rollout,static=static,impulse=approx)
  pairs=stimulus(body.repeat(2,axis=0),pair.ravel())
  full,p=net(x(pairs))
  prob=isolated(x(pairs))[:,0]
  err=float((full[:,j]-prob).abs().max())
  yp=p.cpu().numpy()
  wire=yp[:,:,0].max(1)>=obs.repeat(2)
  read=lambda z:((z[:,j]-midpoint)*sign>0).cpu().numpy()
  original=read(full)
  # Replace only the nominated unit by the opposite calibration centroid.
  delta=torch.tensor(endpoints[(~original).astype(int),j],device=device)-full[:,j]
  flip=full.clone();flip[:,j]+=delta
  wrong=full.clone();wrong[:,other]+=delta
  def rerun(z):return net.head(z).view(-1,T,2).cpu().numpy()
  y1=rerun(flip);y2=rerun(wrong)
  grid_rows=stimulus(body.repeat(len(grid),axis=0),np.tile(grid,N))
  frozen=dict(marker=yp,tripwire=wire,changed_marker=y1,wrong_marker=y2,orig=original,swap=read(flip),remote=read(wrong))
  for key,fn in methods.items():
   est,ok=program(body,fn,12)
   gridp=np.concatenate([fn(r) for r in np.array_split(grid_rows,16)]).reshape(N,-1)
   frozen.update({key:fn(pairs),key+'_grid':gridp,key+'_ratio':est,key+'_ok':ok})
  locked=dump('predictions.npz',**frozen)
  lock('predictions',dict(sha256=locked,standalone_max_error=err))
 print('sealed before evaluation',locked,time.monotonic()-t0,flush=True)
 # No test simulator calls for discovery or program execution.
 truth,tip,reached=sim(pairs,20)
 wire_true=reached>=obs.repeat(2)
 ref=sim(grid_rows,20)[1].reshape(N,-1)
 coarse=sim(grid_rows)[1].reshape(N,-1)
 # Dense reference bracketing, then refine all intervals in a single RK4 batch.
 first=ref.argmax(1)
 low=grid[np.maximum(first-1,0)];high=grid[first]
 fine=np.linspace(low,high,33).T
 fine_truth=sim(stimulus(body.repeat(33,axis=0),fine.ravel()),20)[1].reshape(N,-1)
 valid=(~ref[:,0])&ref[:,-1]&~drift(ref)&~drift(fine_truth)&fine_truth[:,-1]&~fine_truth[:,0]
 oracle=fine[np.arange(N),fine_truth.argmax(1)]
 dump('audit.npz',marker=truth,tipped=tip,wire=wire_true,grid_ref=ref,grid_coarse=coarse,
      fine=fine,fine_truth=fine_truth,valid=valid,ratio=oracle)
 def mse(a):return float(((a-truth)**2).mean())
 different=tip[::2]!=tip[1::2]
 report={}
 for key in methods:
  decision=frozen[key]
  g=frozen[key+'_grid']
  eligible=valid&frozen[key+'_ok']&~drift(g)
  err_N=np.abs(frozen[key+'_ratio']-oracle)*G*body[:,0]
  rel=np.abs(frozen[key+'_ratio']-oracle)/np.maximum(oracle,1.e-7)
  report[key]=dict(counterfactual=stats(decision,tip),
   both_correct=int((decision==tip).reshape(N,2).all(1).sum()),
   both_correct_where_truth_changes=int((decision==tip).reshape(N,2).all(1)[different].sum()),
   monotonicity_failures=int(drift(g).sum()),unbracketed=int((~frozen[key+'_ok']).sum()),
   usable=int(eligible.sum()),within_10pct_over_all_valid=float(((rel<=.10)&eligible).sum()/max(valid.sum(),1)),
   mae_newtons_usable=float(err_N[eligible].mean()) if eligible.any() else None,
   median_relative_error_usable=float(np.median(rel[eligible])) if eligible.any() else None)
 result=dict(protocol='Controlled synthetic hinge dynamics, structured numeric state inputs, normalized corner trajectories. Signed terminal displacement prior. No tip/contact labels in training. No image observations. Split is IID by body. Grid monotonicity is empirical only.',
    seed=SEED,device=device,n_train=len(fit),n_cal=len(cal),n_bodies=N,pairs_with_different_truth=int(different.sum()),
    site=j,losses=losses,forecast_parameters=sum(v.numel() for v in net.parameters()),
    isolated_parameters=sum(v.numel() for v in isolated.parameters()),isolation_max_abs_error=err,
    standalone_disagreements=int((original!=frozen['native']).sum()),
    forecast_mse=mse(yp),swapped_mse=mse(y1),wrong_site_mse=mse(y2),
    swapped_decision_count=int((frozen['swap']!=original).sum()),wrong_site_decision_count=int((frozen['remote']!=original).sum()),
    valid_oracle_brackets=int(valid.sum()),reference_nonmonotonic=int(drift(ref).sum()),
    oracle_resolution_max_N=float(6/96/32*body[:,0].max()*G),
    doubled_time_resolution_flip_fraction=float((ref!=coarse).mean()),
    collision_via_position_forecast=stats(wire,wire_true),
    methods=report,runtime_seconds=round(time.monotonic()-t0,2))
 save('summary.json',result)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
