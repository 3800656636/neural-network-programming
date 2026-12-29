"""Six manual actuator anchors. No language/graph alignment assumed. Outputs only NSM writes."""
from train import *
from discover import label
NAMES=['X+','X-','Y+','Y-','Z+','Z-']
def probes():
 a=torch.zeros(7,4,7,device='cuda')
 a[:,:,6]=-1
 for i in range(6):a[i,:,i//2]=.38*(-1)**i
 return a
def choices(a):
 u=a[:,None].repeat(1,7,1,1,1);u[:,:,2]=probes()
 return u
def reference(m,x,a):
 b=len(a);u=choices(a);z=x[:,None].expand(-1,7,-1,-1,-1).flatten(0,1)
 p,v,*_=m(z,u.flatten(0,1))
 return p[:,-1].reshape(b,7,144,128),v[:,-1].reshape(b,7,144,256)
class Writer(nn.Module):
 def __init__(self,C):
  super().__init__()
  self.register_buffer('centers',C)
  self.cmd=nn.Embedding(6,192)
  self.cl=nn.Embedding(len(C),192)
  self.inp=nn.Linear(512,192)
  self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(192,6,576,dropout=0.,activation='gelu',batch_first=True,norm_first=True)for i in range(2)])
  self.out=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,256))
 def forward(self,h,code):
  c=label(h,self.centers)
  s=self.inp(torch.cat([h,self.centers[c]],-1))+self.cl(c)*.08+self.cmd(code)[:,None]*.22
  return self.out(self.layers(s))*.35
def compile_edits(w,h,code,mode='write',gain=1.):
 delta=w(h,code^1 if mode=='inverse'else code)
 site=delta.detach().square().mean(-1).topk(32).indices
 values=delta.gather(1,site[...,None].expand(-1,-1,256))
 if mode=='shift':site=(site+53)%144
 return Program(site+4*144,values,values.new_full(site.shape,gain if mode!='off'else 0.))
def frozen():
 m=load();state=torch.load('weights/compiler.pt',map_location='cuda',weights_only=True)
 assert state['parent']==digest(m)
 w=Writer(state['model']['centers']).cuda();w.load_state_dict(state['model'])
 return m,w.eval().requires_grad_(False)
def choose(candidates,target):
 # No program tokens, actuator order or teacher labels in the scoring function.
 return (candidates-target[:,None]).square().mean((-1,-2)).argmin(1)
def fit():
 torch.manual_seed(541);m=load();sha=digest(m);X,A,_=make()
 with np.load('runs/graph.npz')as graph:
  assert str(graph['sha'])==sha
  w=Writer(tensors(graph['centers'])).cuda()
 idx=torch.randperm(len(A))[:480];X=X[idx,:3];A=A[idx]
 refs=[reference(m,x,a)for x,a in zip(X.split(4),A.split(4))]
 P,V=[torch.cat(l)for l in zip(*refs)];del refs
 print('fit',V.shape,sum(p.numel()for p in w.parameters()),flush=True)
 opt=torch.optim.AdamW(w.parameters(),lr=.0006,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0006,total_steps=1200,pct_start=.1)
 for j in range(1200):
  ii=torch.randint(len(X),(12,),device='cuda');code=torch.randint(6,(12,),device='cuda')
  h=V[ii,-1];d=V[ii,code]-h
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   delta=w(h,code).float()
   loss=(d-delta).square().mean()/d.square().mean().clamp_min(1e-8)
   if j>=650:
    z=choices(A[ii])[:,-1];t=P[ii,code]
    pred=m(X[ii],z,compile_edits(w,h,code))[0][:,-1]
    err=(pred-t).square().mean()/(P[ii,-1]-t).square().mean().clamp_min(1e-8)
    loss=.15*loss+err
  loss.backward();nn.utils.clip_grad_norm_(w.parameters(),1.);opt.step();sched.step()
  if j%200==199:print(j+1,loss.item(),flush=True)
 assert digest(m)==sha
 torch.save(dict(parent=sha,model=w.state_dict(),names=NAMES),'weights/compiler.pt')
@torch.inference_mode()
def evaluate():
 m,w=frozen();sha=digest(m);out={}
 for task,ids in [('bowl',range(40,45)),('close',range(40,45)),('combo',range(50))]:
  X,A,I=make([task],ids);ii=np.concatenate([np.flatnonzero(I[:,1]==i)[::6]for i in ids]);rows=[]
  for x,a in zip(X[ii,:3].split(4),A[ii].split(4)):
   p,v=reference(m,x,a);z=choices(a)[:,-1];code=torch.arange(6,device='cuda').repeat(len(x))
   ext=lambda t:t.repeat_interleave(6,0)
   res=[]
   for mode in ('off','write','inverse','shift'):
    target=m(ext(x),ext(z),compile_edits(w,ext(v[:,-1]),code,mode))[0][:,-1]
    if mode=='off':assert torch.equal(target,m(ext(x),ext(z))[0][:,-1])
    pick=choose(ext(p[:,:6]),target)
    res.append(pick.reshape(-1,6).cpu().numpy())
   rows.append(np.stack(res,1))
  r=np.concatenate(rows);stats=dict(windows=len(ii),decisions=len(ii)*6)
  for k,mode in enumerate(('off','write','inverse','shift')):
   stats[mode]=float((r[:,k]==np.arange(6)).mean())
  stats['per_axis']=list((r[:,1]==np.arange(6)).mean(0))
  print(task,stats,flush=True);out[task]=stats
  np.savez_compressed(f'runs/{task}_commands.npz',picks=r,index=I[ii])
 assert sha==digest(m)
 Path('runs/commands.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 if 'eval'not in sys.argv:fit()
 evaluate()

