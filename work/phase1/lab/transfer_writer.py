"""Internalize an external camera-specific direction dictionary.
Only the base model, past observations and a visual dictionary form the requested forecast differences.
Calibrate addressed values on local model predictions before unsealing the observed successor.
No optimization of model parameters, no test commands, no pose, no test-time future error feedback.
"""
from wrist_writer import *
from bank import repeat
def paired(m,x,a,sites,d):
 acts=repeat(a,3);u=repeat(x,3)
 where=repeat(sites,3)
 delta=d.transpose(1,2).reshape(-1,32,256)
 return apply(m,u,acts,where,delta).reshape(len(x),3,144,128),apply(m,u,acts,where,-delta).reshape(len(x),3,144,128)
def compile_direction(m,teacher,x,a):
 # The new compiler targets three teacher response fields, preserving their signed meanings.
 with torch.no_grad():
  site,w=sparse(teacher(feat(x,None,False)),32)
  v=.025*w/w.square().mean((1,3),keepdim=True).sqrt().clamp_min(1.e-7)
  wanted=x.new_zeros(len(x),144,3,128).scatter_(1,site[:,:,None,None].expand_as(w),v).transpose(1,2)
 # Invert the frozen final round locally. Directional consistency is the only objective.
 d=x.new_zeros((len(x),32,3,256),requires_grad=True)
 target=wanted.detach()
 opt=torch.optim.Adam([d],lr=.07,fused=True)
 costs=[]
 for it in range(10):
  opt.zero_grad(set_to_none=True)
  pos,neg=paired(m,x,a,site,d)
  ans=.5*(pos-neg)
  cost=(ans-target).square().sum((2,3))/target.square().sum((2,3)).clamp_min(1.e-9)
  (cost.sum()+.0001*d.square().mean((1,3)).sum()).backward()
  opt.param_groups[0]['lr']=.07*(.15+.85*math.cos(it/10.*math.pi*.5)**2)
  opt.step()
  costs.append(cost.detach())
 with torch.no_grad():
  pos,neg=paired(m,x,a,site,d)
  a1,b1=paired(m,x,a,(site+53)%144,d)
  answer=.5*(pos-neg)
  cos=F.cosine_similarity(answer.flatten(2),target.flatten(2),dim=2)
  remaining=(answer-target).square().sum((2,3))/target.square().sum((2,3)).clamp_min(1.e-9)
  return pos,neg,a1,b1,cos,remaining
@torch.no_grad()
def compare(pos,neg,x,y):
 # Primary readout is nearest of the two actual forecasts. Separately test signed response vs observed frame change.
 d=pos-neg
 n=d.square().mean((2,3)).sqrt().clamp_min(1.e-8)
 err=((neg-y[:,None]).square()-(pos-y[:,None]).square()).mean((2,3))/n
 change=((y-x[:,-1])[:,None]*d).mean((2,3))/n
 return err,change
def test():
 m=real_model();teacher=reader(m,False)
 hm=digest(m);ht=digest(teacher)
 ids=[];rows=[];t0=time.time()
 for i,j,x,y,a in batches(range(80,100)):
  # Form the instruction only from the past, then discard both the requested code and teacher before scoring.
  pos,neg,u,v,c,r=compile_direction(m,teacher,x,a)
  scores=torch.cat([*compare(pos,neg,x,y),*compare(u,v,x,y),c,r],1)
  ids.extend([[i,j+k]for k in range(len(x))]);rows.append(scores.cpu().numpy())
  if j==0:print(i,round(time.time()-t0,1),flush=True)
 assert hm==digest(m) and ht==digest(teacher)
 out=np.c_[ids,np.vstack(rows)]
 assert out.shape==(2105,20)
 np.save(R/'transfer_pred.npy',out)
if __name__=='__main__':test()
