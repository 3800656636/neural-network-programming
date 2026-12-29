"""Use separate recorded motor experience (episodes 0-69) to calibrate wrist-space writes.
Only the evaluation stream, 80-99, was used in the prior zero-calibration pass.
"""
from multiview import *
@torch.inference_mode()
def train_features():
 path=verify_video('wrist');ep,idx=episodes()
 net=encoder()
 proj=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 video=av.open(str(path));stream=video.streams.video[0];stream.thread_count=2
 assert stream.frames==len(ep)
 cache=[]
 for k,frame in enumerate(video.decode(video=0)):
  i=ep[k]
  if i>=70:break
  assert abs(float(frame.pts*stream.time_base)*15-k)<.01
  if idx[k]%4 in [0,1]:cache.append(frame.to_ndarray(format='rgb24'))
  if ep[k+1]!=ep[k]:
   count=int((idx[k]+3)//4)
   file=feature_path('wrist',i)
   with np.load(L/f'real/ep{i}.npz')as orig:
    assert count==len(orig['t'])and np.array_equal(orig['t'],np.arange(1,idx[k]+1,4))
   if not file.exists():
    pairs=np.stack(cache[:2*count]).reshape(-1,2,180,320,3)
    h=torch.cat([project(batch(net,pairs[j:j+12]),proj).half()for j in range(0,len(pairs),12)])
    assert torch.isfinite(h).all();np.savez(file,x=h.cpu().numpy())
   cache=[];print('calib',i,count,flush=True)
 video.close()
if __name__=='__main__':train_features()
