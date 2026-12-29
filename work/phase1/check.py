from compiler import *
from encode import encoder,batch
from prepare import project
import h5py
@torch.inference_mode()
def check():
 assert torch.cuda.is_available()
 m,w=frozen();net=encoder()
 print(torch.cuda.get_device_name(0),'state machine',digest(m))
 cfg=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 for name in ['bowl','close','combo']:
  assert len(list(Path(f'data/{name}_z').glob('*.pca.npz')))==50
  with h5py.File(f'data/{name}.hdf5')as f:
   d=f['data/demo_45']
   im=d['obs/agentview_rgb'][:10].reshape(1,10,128,128,3)[0,[0,1,4,5,8,9],::-1].reshape(3,2,128,128,3)
   act=d['actions'][2:14]
  x,a=get(name,45)
  err=(project(batch(net,im).half().float(),cfg)-x[:3]).square().mean().item()
  print(name,'cache MSE',err)
  assert err<.005 and torch.equal(tensors(act).view(3,4,7),a[:3])
  p,v=reference(m,x[None,:3],a[None,:3]);z=choices(a[None,:3])[:,-1]
  inp=x[None,:3]
  base=m(inp,z)[0]
  def edit(mode):
   return m(inp,z,compile_edits(w,v[:,-1],torch.tensor([0],device='cuda'),mode))[0]
  assert torch.equal(base,edit('off'))
  edited=edit('write')
  assert torch.equal(edited[:,:4],base[:,:4]) and not torch.equal(edited[:,4],base[:,4])
  assert torch.equal(base,m(inp,z)[0])
  assert torch.isfinite(edited).all()
 with np.load('runs/graph.npz')as graph:
  assert str(graph['sha'])==digest(m)
  print('groups',len(graph['count']),'propositions',int(graph['count'].sum()))
 print('PASS - camera cache, action indexing, frozen weights, edit locality, rollback')
if __name__=='__main__':check()
