from le_net import *
from le_plan import Patch
os.environ['PUSHT_ACTIONS']='not_used'
root=Path('field/task')
styles=['white','dark','warm','checks','wood']
class Reader(Frozen):
 def tokens(self,x):
  p='encoder.embeddings.'
  x=torch.cat([self.read(p+'cls_token').expand(len(x),1,-1),x],1)+self.read(p+'position_embeddings')
  for j in range(12):
   p=f'encoder.encoder.layer.{j}.'
   z=self.norm(x,p+'layernorm_before',1e-12)
   v=attn(*(self.linear(z,p+'attention.attention.'+s)for s in ['query','key','value']))
   x=x+self.linear(v,p+'attention.output.dense')
   z=F.gelu(self.linear(self.norm(x,p+'layernorm_after',1e-12),p+'intermediate.dense'))
   x=x+self.linear(z,p+'output.dense')
  return self.project(self.norm(x[:,0],'encoder.layernorm',1e-12),'projector')
 def normalize(self,rgb):
  return (self.T(rgb)/255-self.T([.485,.456,.406]))/self.T([.229,.224,.225])
 def whole(self,a):
  p='encoder.embeddings.patch_embeddings.projection.'
  return F.conv2d(a.permute(0,3,1,2),self.read(p+'weight'),self.read(p+'bias'),stride=14).flatten(2).transpose(1,2)
 def pieces(self,a):
  # Each token = sum of 49 contributions (2x2 x RGB -> 192) plus the original shared bias.
  w=self.read('encoder.embeddings.patch_embeddings.projection.weight')
  x=a.reshape(len(a),16,7,2,16,7,2,3).permute(2,5,0,1,4,3,6,7).reshape(49,-1,12)
  y=w.reshape(192,3,7,2,7,2).permute(2,4,3,5,1,0).reshape(49,12,192)
  return torch.bmm(x,y).reshape(49,len(a),256,192)
 def calib(self,key):
  a=self.normalize(np.load(root/f'{key}_cal.npz')['rgb'])
  # Coordinate-wise median of the unpaired background activations and contribution tensors.
  full=self.whole(a).median(0,keepdim=True).values
  chunks=[]
  for i in range(0,49,7):
   # Reduce memory by slicing the contraction across rows of the patch.
   wt=self.read('encoder.embeddings.patch_embeddings.projection.weight')
   w=wt.reshape(192,3,7,2,7,2).permute(2,4,3,5,1,0).reshape(49,12,192)[i:i+7]
   x=a.reshape(len(a),16,7,2,16,7,2,3).permute(2,5,0,1,4,3,6,7).reshape(49,-1,12)[i:i+7]
   chunks.append(torch.bmm(x,w).reshape(7,len(a),256,192).median(1,keepdim=True).values)
  return (full,torch.cat(chunks),a.median(0,keepdim=True).values)
 def scenes(self,rgb,c0,c1):
  a=self.normalize(rgb)
  h=self.whole(a);h0,p0,x0=c0;h1,p1,x1=c1
  same=(h-h1).abs().amax(-1,keepdim=True)<.0002
  hh=torch.where(same,h0,h)
  p=self.pieces(a)
  take=(p-p1).abs().amax(-1,keepdim=True)<.00002
  # subtract only the static source of shift at the native embedding
  h2=h+torch.where(take,p0-p1,0.).sum(0)
  # Conventional RGB-background dictionary, separately identified baseline
  standard=self.whole(torch.where((a==x1).all(-1,keepdim=True),x0,a))
  return self.tokens(torch.cat([h,hh,h2,standard])).reshape(4,len(a),192)
 def encode_views(self):
  old=self.calib('white')
  for style in styles:
   t0=time.time();table=[]
   ref=self.calib(style)if style!='white'else old
   for k in range(0,128,8):
    rgb=np.load(root/f'{style}_{k}.npz')['rgb'].reshape(-1,224,224,3)
    if style=='white':
     zz=torch.cat([self.image(rgb[j:j+8])for j in range(0,len(rgb),8)])[None]
     if k==0:torch.testing.assert_close(zz[0,:4],self.tokens(self.whole(self.normalize(rgb[:4]))),atol=4.e-5,rtol=.0001)
    else:zz=torch.cat([self.scenes(rgb[j:j+4],old,ref)for j in range(0,len(rgb),4)],1)
    table.append(zz.cpu().numpy().reshape(len(zz),8,4,192))
   np.save(root/(style+'_z.npy'),np.concatenate(table,1))
   print('encoded',style,round(time.time()-t0,1),flush=True)
 def plan(self):
  src=json.loads(Path('summary/Le_program.json').read_text())
  K=dict(angle=np.kron(np.eye(5),np.array(src['rotation'])),speed=np.kron(np.array(src['response']).T,np.eye(2)))
  patch=Patch(self,K)
  P=self.T(np.load('data/lewm/metric.npz')['P'])
  clean=self.T(np.load(root/'white_z.npy')[0])
  raw=np.concatenate([np.load(root/f'controls_{k}.npy')for k in range(0,128,8)])
  out={}
  for style in styles:
   bank=self.T(np.load(root/(style+'_z.npy')))
   for method,z in zip(['plain','patch14','patch2','template'],bank):
    predictions=[]
    for k in range(0,128,8):
     inp=z[k:k+8,0,None,None,:].expand(-1,48,3,192).reshape(-1,3,192)
     x=self.preact(self.T(raw[k:k+8]).reshape(-1,5,2))
     h=patch.apply(x,('angle','speed'))
     hist=torch.cat([patch.zero[None].expand(len(h),2,-1),h[:,None]],1)
     predictions.append(self.predict(inp,hist).reshape(8,1,48,192))
    pred=torch.cat(predictions)
    for condition,goal in [('source',clean),('matched',z)]:
     err=pred-goal[:,1:,None]
     for label,cost in [(method,err),('downweight',err@P)]:
      if label=='downweight'and method!='plain':continue
      score=cost.square().mean(-1);assert torch.isfinite(score).all()
      out[style+'_'+condition+'_'+label]=score.cpu().numpy()
   print('planned',style,flush=True)
  np.savez_compressed(root/'decisions.npz',**out)
  self.check()
if __name__=='__main__':
 with torch.inference_mode():
  r=Reader(os.getenv('LE_DEVICE','cuda'));r.encode_views();r.plan()
