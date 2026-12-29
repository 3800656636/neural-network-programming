"""Only the native fifth proposal receives a shared extra control from the 24 calibration scenes.
Generator and all weights frozen. Background images and action values are unchanged."""
from ftx_run import *
import torch.nn.functional as nnf
from stats36 import write
def parts(net,k,goals):
 data=np.load(out/f'd{k}.npz')
 a=T(data['a']);z=T(data['z'][1]).repeat_interleave(8,0)
 v=T(data['v'][1]);y=T(data['y'][1])
 w=z[:,-1].reshape(-1,64,24);u=net.act(a)[:,-1]
 if not goals:y=y.reshape(-1,64,24)
 return z,a,v,w,u,y
def gen(net,w,u,p):
 return w+net.generator(torch.zeros_like(w),torch.cat([w,u,p],-1))
def fit_control(net):
 rows=[];xs=[parts(net,k,False)for k in [0,8,16]]
 _,_,v,w,u,y=[torch.cat(x)for x in zip(*xs)]
 p=v[:,-1]
 # Same additive intervention at a given slot in every scene, no dependence on the target at inference.
 delta=torch.zeros_like(p[:1],requires_grad=True)
 opt=torch.optim.Adam([delta],lr=.32)
 for step in range(401):
  b=gen(net,w,u,p+delta)
  err=(b-y).square().mean()
  if step in [0,20,100,200,400]:
   rows.append(dict(step=step,err=float(err.detach()),rms=float(delta.detach().square().mean().sqrt())))
   print(rows[-1],flush=True)
  if step==400:break
  opt.zero_grad(set_to_none=True);err.backward();opt.step()
 write(out/'calibration.csv',rows)
 return delta.detach()
def balance(net,w,u,p,shift):
 # Remove unequal baseline cost relative to the common expected response to a stationary scene.
 # At every iteration the gradient is only with respect to the new control, never the model.
 x=p.detach()
 for _ in range(3):
  x.requires_grad_(True)
  pred=gen(net,w,u,x)
  e=(pred-w-shift).square().sum((1,2))
  grad=torch.autograd.grad(e.sum(),x)[0]
  gap=(e.reshape(-1,8)-e.reshape(-1,8).mean(1,keepdim=True)).flatten()
  step=gap/grad.square().sum((1,2)).clamp_min(.00001)
  x=(x-step[:,None,None]*grad).detach()
 return x
def main():
 net,reader,comp,d=modules();orig=digest(net)
 offset=fit_control(net)
 shift=torch.cat([parts(net,k,False)[-1]-parts(net,k,False)[3]for k in [0,8,16]]).mean(0,keepdim=True)
 np.savez(out/'feedback.npz',offset=ar(offset),shift=ar(shift))
 f,b=d['forward'],d['back']
 t=time.time()
 for k in range(0,216,8):
  z,a,v,w,u,y=parts(net,k,k>=24)
  ref=d['mx']+(v-d['my'])@b
  dx=[program(comp,ref,j)@f for j in (2,1)]
  native=v[:,-1]
  def enc(p):return gen(net,w,u,p).flatten(1)
  alt=[run(net,z,a,x)[1][:,-1]for x in dx]
  def balanced(p):return enc(balance(net,w,u,p,shift))
  original=enc(native);cal=enc(native+offset)
  bal=balanced(native);both=balanced(native+offset)
  sets=[]
  for j in (0,1):
   p=alt[j]
   pool=dict(null=original,offset=cal,flow_offset=enc(p+offset),offset_wrong=enc(alt[1-j]+offset),equal=bal,flow_equal=balanced(p),equal_wrong=balanced(alt[1-j]),feedback=both,flow_feedback=balanced(p+offset),feedback_wrong=balanced(alt[1-j]+offset))
   vals=torch.stack(list(pool.values()),1).reshape(8,8,len(pool),-1)
   if k>=24:cost=(vals[:,None]-y[:,:,None,None]).square().mean(-1)
   else:cost=(vals-y.reshape(8,8,1,-1)).square().mean(-1)
   assert torch.isfinite(cost).all()
   sets.append(ar(cost))
  np.savez_compressed(out/f'b{k}.npz',cost=np.stack(sets,1),names=list(pool))
  if k%64==0:print('done',k,flush=True)
 assert orig==digest(net)
if __name__=='__main__':main()
