from localstate import *
from corridor import emit
from tick import load_machine,execute
@torch.inference_mode()
def run():
 f=np.load('raw/E45.npz')
 truth=T(f['truth']);n=len(truth)
 # The four record positions denote (left slow, left fast, right slow, right fast).
 # During recording the table occupies the D1 reserve, while the two-ball task keeps executing.
 # The separate event machine has no simulator. It gets the 4 signs via dispatch to a compiled tape.
 raw={};rows=[]
 tgt=torch.tensor([0,1,94,95]).repeat(n)
 cam=emit(tgt,578413)
 def apply_tape(agent,flags):
  st=agent['eye'].code(cam)
  address=(st%4)
  val=flags[torch.arange(n).repeat_interleave(4),address]
  tape=T([ [0,2,0,0,1],[0,3,0,0,1],[0,1,0,0,4]]+[[4,0,0,0,1]]*5).expand(4*n,-1,-1).clone()
  tape[:,1,1]+=val.long()
  a,b=execute(agent,cam,tape,9)
  # independent direct check for velocity, position and stop after reverse, set speed and 4 moves
  mag=truth.flatten()+1;direction=tgt%4<2;edge=(tgt//4)*4
  v=(2*direction.long()+mag-1);xs=[edge+(tgt+2)%4,edge+v]
  for r in range(1,5):xs.append(edge+torch.where(direction,1,-1)*r*mag*4+v)
  xx=torch.stack(xs+[xs[-1]])
  expected=T([2,3,1,1,1,1,0])[:,None].expand(7,n*4).clone();expected[1]+=truth.flatten()
  assert len(b)==7
  valid=(a==tgt)&(b[:,:,0].long()==xx).all(0)&(b[:,:,1].long()==expected).all(0)&(b[-1,:,4]==1)&(b[:-1,:,4]==0).all(0)
  return valid.view(n,4).all(1)
 for j,s in enumerate(S):
  m=Frozen(s);b=load_machine(4101+j)
  h,p,v=testset('sweep',s);seq=commands(n,57000,16)
  for mode in ['mse','classifier','GAN','ensemble','none','unseen']:
   prior=T(f['prior_oneWrong'])*2.
   evidence=T(f[f'{5401+j}_{mode}']) if mode in ['mse','classifier','GAN'] else T(f[mode])
   # Normalization keeps deployment values bounded. Only the stored value carries evidence between observations.
   z=m.read(h);x=m.write(h,cache=prior/32,protect=True)
   motion=v;err=velerr(m.vel(x),motion)
   for i in range(17):
    if i>0:
     fresh=m.load(x)*32+evidence[i-1]
     x=m.write(x,cache=fresh/32,protect=True)
     x=m.turn(x,seq[i-1]);motion=rot(motion,seq[i-1])
     err=torch.maximum(err,velerr(m.vel(x),motion))
    if i not in [0,1,2,4,8,16]:continue
    flags=m.load(x)>0;exact=(flags==truth).all(1);stable=(m.read(x)-z).abs().amax(1)<=.01
    act=apply_tape(b,flags);allok=act&stable&(err<=.10)
    rows.append(dict(seed=s,mode=mode,round=i,table=exact.float().mean().item(),oldBits=stable.float().mean().item(),oldMotion=(err<=.1).float().mean().item(),receiver=act.float().mean().item(),joint=allok.float().mean().item(),strict=(act&stable&(err<=.05)).float().mean().item()))
    raw[f'{s}_{mode}_{i}']=torch.stack([exact,stable,err,act,allok],1)
   print(s,mode,rows[-1]['receiver'],rows[-1]['joint'],flush=True)
 dump('summary/E45_exec_seed.csv',rows)
 dump('summary/E45_exec.csv',grouped(rows,['mode','round'],list(rows[0])[3:]))
 atomicnp('raw/E45_exec.npz',**raw)
if __name__=='__main__':run()

