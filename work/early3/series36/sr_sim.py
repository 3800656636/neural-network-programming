from pushscenes import *
import pygame
from stable_worldmodel.envs.pusht import env as engine
path=Path('semredo')
panel=None
base=engine.DrawOptions
def draw(canvas):
 if panel is not None:canvas.blit(panel,(0,0))
 return base(canvas)
engine.DrawOptions=draw
yy,xx=np.mgrid[:512,:512]
grid=pygame.surfarray.make_surface((np.array([53,78,83])+(((xx//36+yy//36)%2)[...,None])*[119,117,112]).astype('uint8').transpose(1,0,2))
def render(e):
 global panel
 panel=None;w=e.render().copy();panel=grid;t=e.render().copy();panel=None
 return np.stack([w,t])
def trial(e,i):
 seed=95290231+i;r=np.random.default_rng(seed)
 th=r.uniform(-np.pi,np.pi);axis=np.array([np.cos(th),np.sin(th)])
 center=r.uniform(198,314,2);angle=r.uniform(0,2*np.pi)
 origin=center+45*np.array([np.sin(angle),-np.cos(angle)])
 initial=np.r_[center-r.uniform(125,156)*axis,origin,angle,0.,0.]
 t=int(r.choice([21,24,27]))
 theta=th+r.uniform(-.12,.12)+np.repeat(r.normal(0,.11,t//3),3)
 speed=np.r_[np.linspace(.02,r.uniform(.09,.13),18),np.repeat(r.uniform(.15,.25),t-18)]
 a=(speed[:,None]*np.stack([np.cos(theta),np.sin(theta)],1)+r.normal(0,.012,(t,2))).astype('f')
 def action(offset,mag):return np.tile(mag*np.array([np.cos(th+offset),np.sin(th+offset)],'f'),(3,1))
 cand=np.array([action(x,m)for x in [-.8,-.26,.26,.8]for m in [.155,.29]])[r.permutation(8)]
 witness=action(r.uniform(-.86,.86),r.uniform(.15,.295))
 scale=np.array([1.42,1.,-.52])
 hist=[];truth=[];hits=[];goals=[];observed=[]
 for j,g in enumerate(scale):
  ends=[];flags=[]
  for l,b in enumerate([*cand,witness]):
   e.action_scale=100;e.reset(seed=seed,options=dict(state=initial.copy()))
   for h,u in enumerate(a):
    v,_=e.advance(u)
    if j==0 and l==0 and t-9<=h+1 and (h+1)%3==0:hist.append(render(e))
   if j==0 and l==0:old=v.copy()
   assert np.allclose(v,old)
   contact=[]
   for h,u in enumerate(b):
    e.action_scale=100*(g if h else 1.)
    p,flag=e.advance(u);contact.append(flag)
   ends.append(p.copy());flags.append(contact)
   if l==8:goals.append(render(e))
   if i<24 and j==i%3 and l<8:observed.append(render(e))
  truth.append(ends);hits.append(flags)
 assert np.all(np.array(hits)[:,:,0]==np.array(hits)[0,:,0])
 model=dict(past=np.stack(hist,1),a=np.concatenate([np.tile(a[-9:][None],(8,1,1)),cand],1))
 if i>=24:model['goals']=np.stack(goals,1)
 else:model['observe']=np.stack(observed,1)
 return model,dict(seed=seed,old=old,y=truth,contact=hits,scale=scale,witness=witness)
def run():
 e=Record();t=time.time()
 for k in range(0,216,8):
  f=path/'input'/f'x{k}.npz'
  if f.exists():continue
  rows=list(zip(*(trial(e,i)for i in range(k,k+8))))
  for p,v in [(path/'judge'/f'y{k}.npz',rows[1]),(f,rows[0])]:
   np.savez_compressed(p,**{key:np.stack([w[key]for w in v])for key in v[0]})
  print(k,round(time.time()-t,1),flush=True)
if __name__=='__main__':run()
