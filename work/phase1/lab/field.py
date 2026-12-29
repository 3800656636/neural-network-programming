"""Real, recorded DROID. No task names, language, simulator poses, robot states or rewards in model input."""
import sys
sys.path.insert(0,'lab/isolated')
import av,pyarrow.parquet as pq
from models import *
from encode import encoder,batch
from prepare import project
data=L/'real'
def compress():
 table=pq.read_table(data/'robot.parquet',columns=['action','episode_index','frame_index'])
 act=np.stack(table['action'].to_numpy());ep=table['episode_index'].to_numpy();step=table['frame_index'].to_numpy()
 vid=av.open(str(data/'camera.mp4'));stream=vid.streams.video[0];stream.thread_count=3
 assert stream.frames==len(ep)
 net=encoder();proj=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 cache=[];start=time.time()
 for k,f in enumerate(vid.decode(video=0)):
  assert abs(float(f.pts*stream.time_base)*15-k)<.01
  if step[k]%4 in [0,1]:cache.append(f.to_ndarray(format='rgb24'))
  if k+1==len(ep) or ep[k+1]!=ep[k]:
   a=act[ep==ep[k]]
   assert np.array_equal(step[ep==ep[k]],np.arange(len(a)))
   t=np.arange(1,len(a),4);pairs=np.stack(cache[:len(t)*2]).reshape(len(t),2,180,320,3)
   # DROID is logged as (observation_t, action_t). Use actions t .. t+3 to forecast t+4.
   u=a[t[:-1,None]+np.arange(4)]
   cache=[]
   file=data/f'ep{ep[k]}.npz'
   if file.exists():continue
   z=torch.cat([project(batch(net,pairs[i:i+12]),proj).half()for i in range(0,len(t),12)])
   assert torch.isfinite(z).all()
   np.savez(file,x=z.cpu().numpy(),a=u,t=t)
   if ep[k]%10==0:print('video',k,ep[k],time.time()-start,flush=True)
 assert k+1==len(ep)
def field(ids):
 xs=[];us=[];ix=[]
 for i in ids:
  with np.load(data/f'ep{i}.npz')as f:
   z=f['x'];a=f['a']
   if len(z)<4:continue
   st=np.arange(len(z)-3)
   xs.append(z[st[:,None]+np.arange(4)]);us.append(a[st[:,None]+np.arange(3)])
   ix.extend([(i,j)for j in st])
 return tensors(np.concatenate(xs)),tensors(np.concatenate(us)),np.array(ix)
def train_real(n=3200):
 torch.manual_seed(816);X,A,I=field(range(70));V,B,_=field(range(70,80));b=NSMB().cuda()
 opt=torch.optim.AdamW(b.parameters(),lr=.0004,weight_decay=.01,fused=True)
 scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.0004,total_steps=n,pct_start=.08)
 best=np.inf;history=[];start=time.time()
 for j in range(n):
  b.train();ii=torch.randint(len(X),(12,),device='cuda');x=X[ii];a=A[ii]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   p=b(x[:,:3],a)[0];err=(p-x[:,3:]).square().mean((2,3))
   loss=err[:,-1].mean()+.25*err[:,:-1].mean()
  loss.backward();nn.utils.clip_grad_norm_(b.parameters(),1.)
  opt.step();scheduler.step()
  if (j+1)%100==0 or j==0:
   val=valid(b,V,B)
   history.append(dict(step=j+1,val=val,seconds=time.time()-start))
   print('fit',history[-1],flush=True)
   if val<best:
    best=val;torch.save(dict(net=b.state_dict(),sha=digest(b),step=j+1),M/'C.pt')
   dump(R/'C_train.json',history)
def real_model():
 d=torch.load(M/'C.pt',map_location='cuda',weights_only=True)
 m=NSMB().cuda();m.load_state_dict(d['net']);assert d['sha']==digest(m)
 return m.eval().requires_grad_(False)
@torch.inference_mode()
def audit():
 m=real_model();X,A,I=field(range(80,100));rows=[]
 for x,a in zip(X.split(16),A.split(16)):
  z=x[:,:3]
  def pred(u):return m(z,u)[0][:,-1]
  c=a.clone();c[:,-1]=a[:,-1].roll(5,0)
  r=a.clone();r[:,-1,:,:3]*=-1
  P=dict(hold=z[:,-1],normal=pred(a),shift=pred(c),reverse=pred(r),erase=m(z,a,lambda k,v:v*0)[0][:,-1])
  rows.append(torch.stack([(p-x[:,3]).square().mean((1,2))for p in P.values()],1).cpu().numpy())
 h=np.concatenate(rows)
 agg=np.stack([h[I[:,0]==i].mean(0)for i in np.unique(I[:,0])])
 d=dict(columns=list(P),episodes=np.unique(I[:,0]),windows=len(X),mean=agg.mean(0),data=agg)
 print('DROID heldout',len(agg),len(X),list(P),d['mean'],flush=True)
 dump(R/'C_audit.json',d)
if __name__=='__main__':
 if 'test'not in sys.argv:compress();train_real()
 audit()
