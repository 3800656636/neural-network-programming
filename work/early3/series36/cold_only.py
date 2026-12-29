# Program loading and scoring are separated. Integer decompression occurs before the state-dependent forward pass.
import numpy as np,torch,time

torch.set_num_threads(1)
@torch.inference_mode()
def run():
 net=torch.jit.load('net.pt',map_location='cpu')
 c=np.load('book.npz');n=int(c['count'])
 p=torch.tensor(np.load('state.npz')['p'],device='cpu')
 ids=torch.tensor(np.load('access.npz')['programID'],device='cpu')
 scale=torch.tensor(c['scale'],device='cpu');mask=torch.ones(2,device='cpu')
 ans=np.lib.format.open_memmap('reply.npy',mode='w+',shape=(n,len(p),12),dtype='f')
 reference=None
 for j in range(n):
  args=[torch.tensor(c[f'{j}_{b}_v'][c[f'{j}_{b}_r']],device='cpu')for b in range(4)]
  keep=[]
  for i in range(0,len(p),1024):
   sel=slice(i,i+1024)
   a,b=net(p[sel],*(q[ids[sel]]for q in args),scale,mask)
   ans[j,sel]=a.cpu().numpy();keep.append(b)
  now=torch.cat(keep)
  if reference is None:reference=now
  assert torch.equal(reference,now)

 ans.flush()
 np.save('safety.npy',reference.cpu().numpy())
if __name__=='__main__':run()

