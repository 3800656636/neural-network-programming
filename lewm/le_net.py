"""LeWM frozen Push-T inference. Uses the published config and weights.
The action write is after the 10->768 linear transform in action_encoder.embed.
References in docs/23. No remote code is executed.
"""
from pathlib import Path
import torch, numpy as np, hashlib, json,os,time
import torch.nn.functional as F
torch.set_num_threads(3)
home=Path('data/lewm')
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb')as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()
def digest(d):
 h=hashlib.sha256()
 for k,v in d.items():
  h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def attn(q,k,v,causal=False):
 n,t,d=q.shape
 p=[x.reshape(n,t,d//64,64).transpose(1,2)for x in (q,k,v)]
 return F.scaled_dot_product_attention(*p,is_causal=causal).transpose(1,2).reshape(n,t,d)
class Frozen:
 def __init__(self,device):
  assert sha(home/'weights.pt')=='48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607'
  self.device=device
  if device=='cuda':torch.cuda.set_per_process_memory_fraction(.20)
  self.d={k:v.to(device)for k,v in torch.load(home/'weights.pt',weights_only=True,map_location='cpu').items()}
  self.used=set()
  assert len(self.d)==303
  self.params=sum(v.numel()for k,v in self.d.items()if 'running_' not in k and 'tracked' not in k)
  self.dig=digest(self.d)
  path=Path(os.getenv('PUSHT_ACTIONS','data/signals.npz'))
  if path.exists():
   a=np.load(path)['action'].astype(float)
   a=a[np.isfinite(a).all(-1)]
   np.savez(home/'action_stats.npz',mean=a.mean(0),std=a.std(0),train_size=len(a))
  st=np.load(home/'action_stats.npz')
  self.mu=self.T(st['mean']);self.sd=self.T(st['std'])
 def T(self,v):return torch.as_tensor(v,device=self.device,dtype=torch.float32)
 def read(self,k):
  self.used.add(k);return self.d[k]
 def linear(self,x,p):
  return F.linear(x,self.read(p+'.weight'),self.read(p+'.bias')if p+'.bias'in self.d else None)
 def norm(self,x,p,eps=1e-5):
  return F.layer_norm(x,[x.shape[-1]],self.read(p+'.weight'),self.read(p+'.bias'),eps)
 def project(self,x,p):
  x=self.linear(x,p+'.net.0');b=p+'.net.1.'
  x=F.batch_norm(x,self.read(b+'running_mean'),self.read(b+'running_var'),self.read(b+'weight'),self.read(b+'bias'),training=False)
  return self.linear(F.gelu(x),p+'.net.3')
 def image(self,rgb):
  a=(self.T(rgb)/255-self.T([.485,.456,.406]))/self.T([.229,.224,.225])
  p='encoder.embeddings.'
  x=F.conv2d(a.permute(0,3,1,2),self.read(p+'patch_embeddings.projection.weight'),self.read(p+'patch_embeddings.projection.bias'),stride=14).flatten(2).transpose(1,2)
  x=torch.cat([self.read(p+'cls_token').expand(len(x),1,-1),x],1)+self.read(p+'position_embeddings')
  for j in range(12):
   p=f'encoder.encoder.layer.{j}.'
   z=self.norm(x,p+'layernorm_before',1e-12)
   v=attn(*(self.linear(z,p+'attention.attention.'+s)for s in ['query','key','value']))
   x=x+self.linear(v,p+'attention.output.dense')
   z=F.gelu(self.linear(self.norm(x,p+'layernorm_after',1e-12),p+'intermediate.dense'))
   x=x+self.linear(z,p+'output.dense')
  return self.project(self.norm(x[:,0],'encoder.layernorm',1e-12),'projector')
 def preact(self,u):
  a=((u-self.mu)/self.sd).flatten(-2);p='action_encoder.patch_embed'
  a=F.linear(a,self.read(p+'.weight').squeeze(-1),self.read(p+'.bias'))
  return self.linear(a,'action_encoder.embed.0')
 def predict(self,z,h):
  c=F.silu(self.linear(F.silu(h),'action_encoder.embed.2'))
  x=z+self.read('predictor.pos_embedding')[:,:z.size(1)]
  for j in range(6):
   p=f'predictor.transformer.layers.{j}.'
   b,s,g,b2,s2,g2=self.linear(c,p+'adaLN_modulation.1').chunk(6,-1)
   v=self.norm(F.layer_norm(x,[192],eps=1e-6)*(1+s)+b,p+'attn.norm')
   v=attn(*self.linear(v,p+'attn.to_qkv').chunk(3,-1),causal=True)
   x=x+g*self.linear(v,p+'attn.to_out.0')
   v=self.norm(F.layer_norm(x,[192],eps=1e-6)*(1+s2)+b2,p+'mlp.net.0')
   x=x+g2*self.linear(F.gelu(self.linear(v,p+'mlp.net.1')),p+'mlp.net.4')
  return self.project(self.norm(x,'predictor.transformer.norm')[:,-1],'pred_proj')
 def check(self):
  assert self.dig==digest(self.d)
  missing={k for k in self.d.keys()-self.used if 'num_batches_tracked'not in k}
  assert not missing,missing
def encode(net):
 t=time.time()
 for k in range(0,256,8):
  dest=home/f'z{k:03d}.npy'
  rgb=np.load(home/f'obs{k:03d}.npz')['rgb'].reshape(-1,224,224,3)
  zz=torch.cat([net.image(rgb[j:j+14])for j in range(0,len(rgb),14)])
  assert torch.isfinite(zz).all()
  np.save(dest,zz.cpu().reshape(8,7,192).numpy())
  if k%32==0:print('ViT',k,len(zz),zz.std().item(),round(time.time()-t,1),flush=True)
if __name__=='__main__':
 with torch.inference_mode():
  n=Frozen(os.getenv('LE_DEVICE','cuda'))
  print(n.params,n.dig,n.mu,n.sd,flush=True)
  encode(n)
  z=n.image(np.load(home/'obs000.npz')['rgb'][:,0])
  print(n.predict(z[:,None].expand(-1,3,-1),n.preact(n.T(np.zeros((8,3,5,2))))).std().item(),flush=True)
  n.check()
