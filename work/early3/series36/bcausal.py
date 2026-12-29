from atrain import *
from relate import agg
torch.set_num_threads(1)
def data(s,n,offset=0):
 st=states(n,5066470+s+offset)
 ids,prev,now=st;vel=(now-prev+4)%8-4
 q=commands(n,5076870+s+offset)[0];q[:,1]=0
 z=q.clone();z[:,1]=2
 mask=(ids==q[:,:1]);row=torch.arange(n);u=mask.int().argmax(1)
 ref=world(*st,q);goal=world(*st,z)
 v1=vel.sign()*(3-vel.abs());new=(now-v1)%8
 cf=(ids,torch.where(mask,new,prev),now)
 assert torch.equal(goal,world(*cf,q))
 x,c=encode(*st,q);z,_=encode(*cf,q)
 w=states(n,5145830+s+offset)
 # Unrelated donor: same designated ID moving at the desired velocity. Two variants, with or without matching its current position.
 v=vel[mask];vel_star=v1[mask];newm=now[mask]
 donor=[]
 for matched in [0,1]:
  m=w[0]==q[:,:1]
  final=w[2].clone()
  if matched:final[m]=newm
  a=(final[m]-vel_star)%8
  prev1=w[1].clone();prev1[m]=a
  xx,cc=encode(w[0],prev1,final,q)
  donor.append((xx,cc,m))
 return x,c,z,ref,goal,mask,u,v,newm,donor
def probe(net,x,c):
 return net(x,c,trace=True)
def make(net,s):
 x,c,z,ref,goal,mask,u,v,pos,don=data(s,8192,527512)
 def f(X):return torch.cat([net(a,b,trace=True)[1] for a,b in zip(X.split(256),c.split(256))])
 p,q=f(x),f(z)
 rows=torch.arange(len(x))
 diff=(q-p)[rows,:,u]
 # Mean paired shift for a familiar group, also with conditioning on position. These are supervised intervention diagnostics.
 plain=torch.zeros(5,3,net.d);local=torch.zeros(5,8,3,net.d)
 for a in [-2,-1,1,2]:
  plain[a+2]=diff[v==a].mean(0)
  for j in range(8):local[a+2,j]=diff[(v==a)&(pos==j)].mean(0)
 return plain,local
@torch.inference_mode()
def run_one(net,name,s,n=2048):
 x,c,z,ref,goal,mask,u,v,pos,don=data(s,n)
 base,p,h=probe(net,x,c);oracle,alt,hh=probe(net,z,c)
 orig=base.argmax(2);og=oracle.argmax(2)
 assert (ref[mask]!=goal[mask]).all()
 src=[]
 for a,b,m in don:
  q=probe(net,a,b)[1].transpose(1,2)[m]
  src.append(q)
 plain,local=make(net,s)
 pairs=[];audit={};r=torch.arange(n)
 def observe(mode,out):
  y=out.argmax(2)
  t=(y==goal)[mask];side=((y==orig)|mask).all(1)
  direction=((((y[mask]-pos+4)%8-4).sign())==v.sign())
  valid=(orig==ref).all(1)&(og==goal).all(1)
  exact=(y==goal).all(1);stay=(y==orig).all(1)
  pairs.append(dict(name=name,seed=s,mode=mode,n=n,target=float(t.float().mean()),otherKeep=float(side.float().mean()),all=float(exact.float().mean()),baseRight=int(valid.sum()),pairOnly=float(exact[valid].float().mean()),direction=float(direction.float().mean()),stay=float(stay.float().mean())))
  audit[mode]=y.byte()
 observe('clean',base);observe('correctInput',oracle)
 def plab(mode,get,which=mask,ticks=(0,1,2),factor=1.):
  def patch(i,a):
   if i not in ticks:return a
   return torch.where(which[:,:,None],a+(get(i,a)-a)*factor,a)
  observe(mode,net(x,c,patch=patch))
 plab('disable',lambda i,a:a*0)
 plab('holdOld',lambda i,a:h[:,i-1] if i>0 else net.slot+net.low(x))
 plab('amplify',lambda i,a:a*1.5)
 plab('attenuate',lambda i,a:a*.5)
 plab('wrongSlot',lambda i,a:alt[r,i,u][:,None],which=mask.roll(1,1))
 plab('wrongCase',lambda i,a:alt[r.roll(1),i,u.roll(1)][:,None])
 for k in range(3):plab(f'only{k+1}',lambda i,a:alt[:,i],ticks=[k])
 plab('pairedHalf',lambda i,a:alt[:,i],factor=.5)
 plab('paired',lambda i,a:alt[:,i])
 plab('pairedExtra',lambda i,a:alt[:,i],factor=1.5)
 plab('joint',lambda i,a:alt[:,i],which=torch.ones_like(mask))
 plab('donorVel',lambda i,a:src[0][:,i,None])
 plab('donorVelPos',lambda i,a:src[1][:,i,None])
 plab('meanVel',lambda i,a:p[:,i]+plain[v+2,i,None])
 plab('meanVelPos',lambda i,a:p[:,i]+local[v+2,pos,i,None])
 # Further partition causal pathway at the last state, read attention, and low skip using the same trained weights.
 def readstate(l,b):
  low=net.low(l)
  f=F.scaled_dot_product_attention(net.pick(low),b,b)
  return net.read(torch.cat([low,f,b],2))
 torch.testing.assert_close(readstate(x,h[:,-1]),base)
 observe('swapFinalState',readstate(x,torch.where(mask[:,:,None],hh[:,-1],h[:,-1])))
 observe('swapAllState',readstate(x,hh[:,-1]))
 observe('swapLowOnly',readstate(z,h[:,-1]))
 # Positive control using a supported switch-speed instruction, no changed input.
 switch=c.clone();switch[:,4:]=0;switch[:,6]=1
 observe('command',net(x,switch))
 atomicnp('raw/B3_'+name+'_'+str(s)+'.npz',**audit,goal=goal,ref=ref,address=u,direction=v.sign())
 return pairs
def main():
 rows=[]
 for s in S:
  for name in ['full','replace','dual','hierarchy','state','competition']:
   net=getnet(name,s)
   u=run_one(net,name,s);rows+=u
   print(name,s,[(r['mode'],round(r['all'],3))for r in u if r['mode']in ['paired','donorVel','swapFinalState','swapLowOnly','meanVelPos']],flush=True)
 dump('summary/B3_seed.csv',rows)
 dump('summary/B3.csv',agg(rows,['name','mode'],list(rows[0])[3:]))
if __name__=='__main__':main()

