from pathlib import Path
import os,sys,time,hashlib,json
import numpy as np,h5py,torch
import torch.nn.functional as F
from src.hub.backbones import vjepa2_1_vit_base_384,_clean_backbone_key
torch.set_num_threads(3)
def encoder():
 small=Path('weights/encoder.pt')
 net,head=vjepa2_1_vit_base_384(pretrained=False)
 del head
 if not small.exists():
  path=Path('weights/vjepa2_1_vitb_dist_vitG_384.pt')
  f=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
  print('keys',list(f),flush=True)
  sd=_clean_backbone_key(f['ema_encoder'])
  net.load_state_dict(sd,strict=True)
  torch.save(net.state_dict(),small)
 else:net.load_state_dict(torch.load(small,map_location='cpu',weights_only=True),strict=True)
 print('frozen ViT-B',sum(p.numel()for p in net.parameters()),flush=True)
 return net.eval().requires_grad_(False).cuda()
@torch.inference_mode()
def batch(net,frames):
 # Independent 2-frame clips ending at observation t. No future frames or bidirectional history across clips.
 v=torch.as_tensor(np.ascontiguousarray(frames),device='cuda')
 x=v.flatten(0,1).permute(0,3,1,2).float()/255
 x=F.interpolate(x,(384,384),mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 with torch.autocast('cuda',dtype=torch.bfloat16):
  h=net(x.reshape(-1,2,3,384,384).transpose(1,2))
 assert h.shape[1:]==(576,768) and torch.isfinite(h).all()
 return F.avg_pool2d(h.float().transpose(1,2).reshape(-1,768,24,24),2).flatten(2).transpose(1,2).contiguous()
def prepare(net,key,limit):
 src=Path('data')/(key+'.hdf5')
 dest=Path('data')/(key+'_z')
 dest.mkdir(exist_ok=True)
 with h5py.File(src,'r')as f:
  demos=f['data']
  print(key,'episodes',len(demos),'convention',demos.attrs.get('macros_image_convention'),list(demos['demo_0/obs']),flush=True)
  t=time.time()
  for i in range(min(limit,len(demos))):
   file=dest/f'{i}.npz'
   if file.exists():continue
   ep=demos[f'demo_{i}']
   obs=ep['obs/agentview_rgb'];acts=ep['actions'][:].astype('f')
   assert acts.shape==(len(obs),7)
   idx=np.arange(1,len(obs),4)
   if len(idx)<5:raise ValueError(i)
   frames=obs[:][np.stack([idx-1,idx],1)][:,:,::-1]
   z=torch.cat([batch(net,frames[k:k+16])for k in range(0,len(idx),16)]).half()
   a=acts[idx[:-1,None]+1+np.arange(4)]
   np.savez(file,alignment=1,z=z.cpu().numpy(),a=a,t=idx)
   if i%5==0:print(key,i,obs.shape,z.shape,round(time.time()-t,1),'sec peak MB',torch.cuda.max_memory_allocated()//10**6,flush=True)
if __name__=='__main__':
 net=encoder()
 test=batch(net,np.zeros((2,2,128,128,3),np.uint8))
 print(test.shape,test.std().item(),flush=True)
 for task in sys.argv[1:]:prepare(net,task,int(os.environ.get('MAX_EPISODES','50')))


