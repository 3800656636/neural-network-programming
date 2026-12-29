"""Strict camera transfer. Same 20 motion sequences, different lenses. Freeze *every* fitted file.
No cross-view fitting; no calibration images from the second and wrist cameras.
"""
from vision_directions import *
from field import encoder,batch,project,av,pq
from prior import trigger,mse,COL,get_up,routing

import hashlib,os
FILES={'side':'camera2.mp4','wrist':'wrist.mp4'}
def episodes():
 tab=pq.read_table(L/'real/robot.parquet',columns=['episode_index','frame_index'])
 return tab['episode_index'].to_numpy(),tab['frame_index'].to_numpy()
def verify_video(key):
 p=L/'real'/FILES[key];meta=read(L/'real/droid_files.json')
 obj=meta['siblings'][8 if key=='side'else 9]
 assert p.stat().st_size==obj['size']
 h=hashlib.sha256()
 with p.open('rb')as f:
  while block:=f.read(1024*512):h.update(block)
 assert h.hexdigest()==obj['lfs']['sha256']
 return p
def feature_path(key,i):
 return L/f'real/{key}{i}.npz'
@torch.inference_mode()
def extract(key,net,proj):
 p=verify_video(key);ep,t=episodes()
 if all(feature_path(key,i).exists() for i in range(80,100)):return
 stream_container=av.open(str(p));stream=stream_container.streams.video[0]
 stream.thread_count=2
 assert stream.frames==len(t)
 first=int(np.flatnonzero(ep==80)[0]);stream_container.seek(int(first/(15*float(stream.time_base))),stream=stream,backward=True)
 frames=[];expected=first
 for frame in stream_container.decode(video=0):
  exact=float(frame.pts*stream.time_base)*15.
  k=round(exact)
  if k<first:continue
  assert abs(exact-k)<.01 and k==expected,(k,expected)
  expected+=1
  if t[k]%4 in (0,1):frames.append(frame.to_ndarray(format='rgb24'))
  if k==len(ep)-1 or ep[k]!=ep[k+1]:
   i=ep[k];count=int((t[k]+3)//4)
   file=feature_path(key,i)
   with np.load(L/f'real/ep{i}.npz')as orig:
    assert count==len(orig['t']) and np.array_equal(orig['t'],np.arange(1,t[k]+1,4))
   if not file.exists():
    pairs=np.stack(frames[:2*count]).reshape(-1,2,180,320,3)
    z=torch.cat([project(batch(net,pairs[j:j+12]),proj).half()for j in range(0,len(pairs),12)])
    assert torch.isfinite(z).all()
    np.savez(file,x=z.cpu().numpy())
    print('camera',key,i,count,flush=True)
   frames=[]
 assert expected==len(ep)
 stream_container.close()
def summarise(m,x,Y,U,h,ix,camera_output):
 p,v,*_=m(x,U)
 null=U.clone();null[:,-1]=0.
 v0=m(x,null)[1]
 status=(((v-v0).mean(2).flatten(1)-h[0])@h[1])-h[2]
 actual=diff(p[:,-1],Y)
 cleared=diff(m(x,U,lambda k,v:v*0.)[0][:,-1],Y)
 return torch.stack([status,actual,cleared],1).cpu().numpy()
@torch.inference_mode()
def evaluate(key):
 m=real_model();g=read(M/'vision_gain.json');assert g['sha']==digest(m)
 z=np.load(M/'Cstate.npz');h=(tensors(z['mu']),tensors(z['q']),float(z['offset']))
 axis,sign=get_up();code=tensors(routing()[:,axis]*sign)
 allrows=[];t0=time.time()
 for i in range(80,100):
  with np.load(feature_path(key,i))as f:Z=tensors(f['x'])
  with np.load(L/f'real/ep{i}.npz')as f:
   t=f['t'];u=tensors(f['a'])
   assert len(t)==len(Z)
  n=len(t)-3
  prior=Z.new_zeros((1,3));items=[]
  for k in range(0,n,8):
   ids=torch.arange(k,min(k+8,n),device=Z.device)[:,None]+torch.arange(3,device=Z.device)
   X=Z[ids];Y=Z[ids[:,-1]+1]
   prior,w=analyze(m,X,Y,prior,False,g['gain'])
   src=summarise(m,X,Y,u[ids],h,ids,w)
   items.append(np.c_[w.cpu().numpy(),src])
  # Columns are identical to the original visual inverse features. Only latent mode uses completed actions.
  rows=np.c_[np.full(n,i),np.arange(n),t[2:-1],np.vstack(items)]
  armed=trigger(rows[:,:2],rows[:,-3]>0)
  sel=np.flatnonzero(armed);ref=rows[:,3].copy();combined=rows[:,4].copy()
  for j in range(0,len(sel),8):
   ix=sel[j:j+8]
   start=torch.as_tensor(ix,device=Z.device,dtype=torch.long)
   x=Z[start[:,None]+torch.arange(3,device=Z.device)];y=Z[start+3]
   prev=tensors(rows[ix,18:21])*g['gain']
   vals=mse(m,x,y,code,.5,prev).cpu().numpy()
   np.testing.assert_allclose(rows[ix,3],vals[:,0],rtol=.0003,atol=1.e-6)
   np.testing.assert_allclose(rows[ix,4],vals[:,4],rtol=.0003,atol=1.e-6)
   ref[ix]=vals[:,1];combined[ix]=vals[:,5]
  allrows.append(np.c_[rows,armed,ref,combined])
  print('forecast',key,i,n,round(time.time()-t0,1),flush=True)
 A=np.vstack(allrows);assert digest(m)==g['sha']
 columns=list(np.load(R/'vision_only.npz')['cols'])+['status','normal','erase','armed','prior','both']
 assert A.shape==(2105,len(columns))
 np.savez_compressed(R/f'vision_{key}.npz',cols=columns,rows=A)
def compress():
 net=encoder()
 proj=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 for key in FILES:extract(key,net,proj)
if __name__=='__main__':
 if 'test'not in sys.argv:compress()
 torch.cuda.empty_cache()
 for k in FILES:
  if not (R/f'vision_{k}.npz').exists():evaluate(k)
