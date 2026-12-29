"""Self-supervised, wrist-only NSM W. No labels, episode descriptors, hold sensors or robot poses in training.
An instance receives three observation tubes and three action chunks and predicts the next tube.
"""
from wrist_data import *
from base import torch,tensors,digest
from models import NSMB
from encode import encoder,batch
from prepare import project
import gc
dataW=W/'latent';dataW.mkdir(exist_ok=True)
def fitplan():return read(P/'wrist.json')
def paths(r):return dataW/('id'+str(r['ep'])+'.npz')
@torch.inference_mode()
def encode():
 cfg=fitplan();rows=cfg['episodes'];ep=rows[0]['ep']
 net=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 def vision(imgs):
  pairs=imgs.reshape(-1,2,*imgs.shape[-3:])
  return torch.cat([project(batch(net,pairs[i:i+12]),pca).half()for i in range(0,len(pairs),12)]).cpu().numpy()
 t=time.time()
 if not (W/'blind_z.npz').exists():
  c=[]
  for r in cfg['blind']:
   with np.load(W/'hand'/f"{r['num']}.npz")as d:c.append(vision(d['rgb']))
   if len(c)%50==0:print('unlabeled holdout vectors',len(c),flush=True)
  np.savez(W/'blind_z.npz',x=np.stack(c));del c
 remaining=[r for r in rows if not paths(r).exists()]
 if not remaining:return
 # Only *commanded* velocities and gripper target, not the observed hand state.
 a=pq.ParquetFile(base/'robot0.parquet').read(columns=['action.cartesian_velocity','action.gripper_position'],use_threads=False)
 U=a[0].combine_chunks().values.to_numpy().reshape(-1,6);A=a[1].to_numpy()
 stream=av.open(str(video('hand',1)));s=stream.streams.video[0];s.thread_count=2
 i=0;r=remaining[0];pix=[];start=r['hand'][1]
 stream.seek(int((max(0,start-120)/15)/s.time_base),stream=s,backward=True)
 for frame in stream.decode(video=0):
  f=frame.pts*s.time_base*15;rel=round(f)-start
  if rel<0:continue
  assert abs(f-round(f))<.01 and rel<r['n']
  if rel%4 in [0,1]:pix.append(frame.to_ndarray(format='rgb24'))
  if rel==r['n']-1:
   tix=np.arange(1,r['n'],4);m=len(tix)
   assert len(pix)>=2*m
   z=vision(np.stack(pix[:2*m]));pix=[]
   act=tix[:-1,None]+np.arange(4)+r['offset']
   y=np.concatenate([U[act],2*A[act,None]-1.],-1).astype('float32')
   assert z.shape==(m,144,128)and y.shape==(m-1,4,7)
   assert np.isfinite(z).all()and np.isfinite(y).all()
   p=paths(r);tmp=p.with_suffix('.temp.npz')
   np.savez(tmp,x=z,a=y);tmp.replace(p)
   if i%25==0:print('episode',r['ep'],'remaining',len(remaining)-i,'seconds',round(time.time()-t,1),flush=True)
   i+=1
   if i==len(remaining):break
   r=remaining[i];start=r['hand'][1]
 assert i==len(remaining)
 stream.close();print('done wrist encode',round(time.time()-t,1),flush=True)
def cache(split):
 rows=[r for r in fitplan()['episodes'] if r['split']==split]
 n=sum(len(range(1,r['n'],4))for r in rows)
 # Copy each unique frame once, gather overlapping windows lazily in VRAM.
 X=torch.empty(n,144,128,device='cuda',dtype=torch.float16);A=X.new_zeros((n,4,7),dtype=torch.float32)
 o=0;starts=[]
 for r in rows:
  with np.load(paths(r))as d:
   h,y=d['x'],d['a'];k=len(h)
   X[o:o+k].copy_(torch.from_numpy(h));A[o:o+k-1].copy_(torch.from_numpy(y))
   starts.extend(range(o,o+k-3));o+=k
 assert o==n
 return X,A,torch.tensor(starts,dtype=torch.long,device='cuda')
def minibatch(table,t):
 X,A,_=table
 ix=t[:,None]+torch.arange(4,device='cuda')
 return X[ix].float(),A[ix[:,:3]]
@torch.inference_mode()
def evaluation(m,data,full=False):
 m.eval();val=[];sums=[]
 for i in data[2].split(12):
  x,u=minibatch(data,i);y=x[:,3]
  predict=lambda v:m(x[:,:3],v)[0][:,-1]
  err=lambda z:(z-y).square().mean((1,2))
  q=[err(predict(u)),err(x[:,2])]
  if full:q.extend([err(predict(u.roll(5,0))),err(predict(u*0))])
  val.append(torch.stack(q,1))
 z=torch.cat(val).mean(0).tolist()
 return dict(zip(['forecast','copy','shuffled_action','zero_action'],z))
def loadw():
 d=torch.load(M/'wrist.pt',map_location='cuda',weights_only=True)
 m=NSMB().cuda();m.load_state_dict(d['net']);assert digest(m)==d['sha']
 return m.eval().requires_grad_(False)
def train(n=8500):
 torch.manual_seed(12983)
 tr=cache('train');val=cache('valid')
 print('windows',len(tr[2]),len(val[2]),flush=True)
 m=NSMB().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.00042,weight_decay=.01,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00042,total_steps=n,pct_start=.085)
 best=float('inf');t=time.time();log=[];P0=M/'wrist.pt'
 for step in range(1,n+1):
  m.train()
  ids=tr[2][torch.randint(len(tr[2]),(16,),device='cuda')];x,a=minibatch(tr,ids)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=m(x[:,:3],a)[0]
   err=(z-x[:,3:]).square().mean((2,3))
   loss=err[:,-1].mean()+.25*err[:,:-1].mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step();sched.step()
  if step in [1,100]or step%500==0 or step==n:
   record=dict(step=step,**evaluation(m,val),seconds=time.time()-t)
   print(record,flush=True);log.append(record);save(R/'wrist_training.json',log)
   if record['forecast']<best:
    best=record['forecast'];tmp=M/'wrist_temp.pt'
    torch.save(dict(net=m.state_dict(),sha=digest(m),chosen=record),tmp);tmp.replace(P0)
 del m,tr,val,opt,sched
 gc.collect();torch.cuda.empty_cache();w=loadw();d=cache('forecast')
 r=dict(sha=digest(w),parameters=sum(p.numel()for p in w.parameters()),windows=len(d[2]),**evaluation(w,d,True))
 print('test',r,flush=True);save(R/'wrist_forecast.json',r)
if __name__=='__main__':
 for s in sys.argv[1:]:{'encode':encode,'train':train}[s]()

