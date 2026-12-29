from sr_sim import *
from pathlib import Path
o=Path('lex2')
def scene(e,i):
 seed=173104000+i;r=np.random.default_rng(seed)
 th=r.uniform(-np.pi,np.pi);axis=np.array([np.cos(th),np.sin(th)])
 center=r.uniform(198,314,2);angle=r.uniform(0,2*np.pi)
 origin=center+45*np.array([np.sin(angle),-np.cos(angle)])
 initial=np.r_[center-r.uniform(125,156)*axis,origin,angle,0.,0.]
 t=int(r.choice([21,24,27]))
 theta=th+r.uniform(-.12,.12)+np.repeat(r.normal(0,.11,t//3),3)
 speed=np.r_[np.linspace(.02,r.uniform(.09,.13),18),np.repeat(r.uniform(.15,.25),t-18)]
 a=(speed[:,None]*np.stack([np.cos(theta),np.sin(theta)],1)+r.normal(0,.012,(t,2))).astype('f')
 def action(offset,mag):return np.tile(mag*np.array([np.cos(th+offset),np.sin(th+offset)],'f'),(3,1))
 cand=np.array([action(x,m)for x in [-2.6,-1.25,-.64,-.20,.20,.64,1.25,2.6]for m in [.155,.29]])[r.permutation(16)]
 witness=action(r.uniform(-.91,.91),r.uniform(.15,.295))
 hist=[];ends=[];flags=[];fut=[]
 for l,b in enumerate([*cand,witness]):
  e.reset(seed=seed,options=dict(state=initial.copy()))
  for h,u in enumerate(a):
   v,_=e.advance(u)
   if l==0 and t-9<=h+1 and (h+1)%3==0:hist.append(render(e))
  if l==0:old=v.copy()
  assert np.allclose(v,old)
  contact=[]
  for h,u in enumerate(b):
   p,flag=e.advance(u);contact.append(flag)
  ends.append(p.copy())
  fut.append(render(e))
  for u in b:
   _,flag=e.advance(u);contact.append(flag)
  flags.append(contact)
 return dict(past=np.stack(hist,1),a=np.concatenate([np.tile(a[-9:][None],(16,1,1)),cand],1),future=np.stack(fut,1)),dict(seed=seed,old=old,y=ends,contact=flags,witness=witness)
def run():
 e=Record();t=time.time()
 for k in range(0,896,8):
  f=o/'in'/f'x{k}.npz'
  if f.exists():continue
  rows=list(zip(*(scene(e,i)for i in range(k,k+8))))
  for p,v in [(o/'labels'/f'y{k}.npz',rows[1]),(f,rows[0])]:
   np.savez_compressed(p,**{key:np.stack([w[key]for w in v])for key in v[0]})
  if k%32==0:print(k,round(time.time()-t,1),flush=True)
if __name__=='__main__':run()
