from field_visual import *
@torch.inference_mode()
def run():
 n=Reader(os.getenv('LE_DEVICE','cuda'))
 src=json.loads(Path('summary/Le_program.json').read_text())
 K=dict(angle=np.kron(np.eye(5),np.array(src['rotation'])),speed=np.kron(np.array(src['response']).T,np.eye(2)))
 patch=Patch(n,K)
 P=n.T(np.load('data/lewm/metric.npz')['P'])
 raw=np.concatenate([np.load(root/f'controls_{k}.npy')for k in range(0,128,8)])
 target=[]
 for k in range(0,128,8):
  rgb=np.load(root/f'repark_{k}.npz')['rgb']
  target.append(n.image(rgb).reshape(8,3,192))
 target=torch.cat(target)
 out={}
 for style in styles:
  bank=n.T(np.load(root/(style+'_z.npy')))
  for method,z in zip(['plain','patch14','patch2','template'],bank):
   if method=='patch14':continue
   predictions=[]
   for k in range(0,128,8):
    inp=z[k:k+8,0,None,None,:].expand(-1,48,3,192).reshape(-1,3,192)
    x=n.preact(n.T(raw[k:k+8]).reshape(-1,5,2))
    h=patch.apply(x,('angle','speed'))
    hist=torch.cat([patch.zero[None].expand(len(h),2,-1),h[:,None]],1)
    predictions.append(n.predict(inp,hist).reshape(8,1,48,192))
   pred=torch.cat(predictions)
   err=pred-target[:,:,None]
   for label,cost in [('original',err),('stable',err@P)]:
    score=cost.square().mean(-1);assert torch.isfinite(score).all()
    out[style+'_'+method+'_'+label]=score.cpu().numpy()
 np.savez_compressed(root/'object.npz',**out)
 n.check()
if __name__=='__main__':run()
