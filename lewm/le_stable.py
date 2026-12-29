"""Exploratory change to the goal metric only. No grading data, contacts or state labels."""
from le_plan import *
def source_delta(net):
 f=home/'old_changes.npz'
 if not f.exists():
  items=sorted(Path('data/push').glob('0_????.npz'))
  assert len(items)==64
  dif=[]
  for src in items:
   frames=np.load(src)['rgb'][:,:2]
   a=frames.reshape(-1,224,224,3)
   z=torch.cat([net.image(a[i:i+16])for i in range(0,len(a),16)]).reshape(-1,2,192)
   dif.append((z[:,1]-z[:,0]).cpu().numpy())
  np.savez_compressed(f,delta=np.concatenate(dif))
 d=np.load(f)['delta'].astype('d');assert d.shape==(1024,192)
 C=d.T@d/len(d);scale=C.trace()/192
 s,U=np.linalg.eigh(C)
 P=U*(1+s/scale)**(-.5)
 np.savez(home/'metric.npz',P=P,scale=scale,s=s)
 print('moment',scale,s[-1],(1/(1+s/scale)).sum(),flush=True)
 return net.T(P)
@torch.inference_mode()
def stable():
 n=Frozen(os.getenv('LE_DEVICE','cuda'));P=source_delta(n)
 src,K=sources()
 p=Patch(n,K)
 old=np.load('raw/le_choices.npz')
 idx=old['methods'].tolist().index('both');allcost=[];t=time.time()
 if not Path('data/push/0_0000.npz').is_file()or not 'encoder.layernorm.weight'in n.used:
  n.image(np.load(home/'obs000.npz')['rgb'][:,0])
 for k in range(0,256,8):
  z=n.T(np.load(home/f'z{k:03d}.npy'))
  raw=n.T(np.load(home/f'obs{k:03d}.npz')['actions']).reshape(-1,5,2)
  x=z[:,0,None,None,:].expand(-1,48,3,192).reshape(-1,3,192)
  h=p.apply(n.preact(raw),('angle','speed'))
  hist=torch.cat([p.zero[None].expand(len(h),2,-1),h[:,None]],1)
  y=n.predict(x,hist).reshape(len(z),48,192)
  err=y[:,None]-z[:,1:,None]
  torch.testing.assert_close(err.square().mean(-1),n.T(old['cost'][k:k+len(z),idx]),atol=1e-6,rtol=2.e-5)
  cost=(err@P).square().mean(-1)
  allcost.append(cost.cpu().numpy())
 n.check()
 cost=np.concatenate(allcost)
 np.savez_compressed('raw/le_stable.npz',choices=cost.argmin(-1),cost=cost)
 print('complete',cost.shape,round(time.time()-t,2),flush=True)
if __name__=='__main__':stable()
