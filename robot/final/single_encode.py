"""Sim-only single-skill subset. Same frozen video backbone and preexisting training-only PCA."""
from encode import *
from prepare import project
@torch.inference_mode()
def run():
 net=encoder();pca=torch.load('weights/project.pt',weights_only=True,map_location='cuda')
 for task in ('cup','stove','pan'):
  dest=Path('data')/(task+'_z')
  dest.mkdir(exist_ok=True);t=time.time()
  with h5py.File('data/'+task+'.hdf5')as f:
   for i in range(50):
    file=dest/f'{i}.pca.npz'
    if file.exists():continue
    ep=f[f'data/demo_{i}'];obs=ep['obs/agentview_rgb']
    act=ep['actions'][:].astype('f');idx=np.arange(1,len(obs),4)
    assert obs.shape[0]==len(act)
    assert abs(ep['obs/joint_states'][:-1]-ep['states'][1:,1:8]).mean()<.01
    frames=obs[:][np.stack([idx-1,idx],1)][:,:,::-1]
    x=torch.cat([project(batch(net,frames[k:k+12]).half().float(),pca).half()for k in range(0,len(idx),12)])
    a=act[idx[:-1,None]+1+np.arange(4)]
    np.savez(file,x=x.cpu().numpy(),a=a,t=idx)
    if i%5==0:print(task,i,x.shape,int(time.time()-t),flush=True)
if __name__=='__main__':run()

