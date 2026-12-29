"""Read-only execution from the compiled states. No correct speaker or digit labels."""
from voice_transcript import AudioMachine,load,torch,np,Path
import sys,time,os
F=Path('data/audio60');R=Path('raw/audio60')
torch.set_num_threads(2)
@torch.inference_mode()
def run():
 dev='cuda'if 'cuda'in sys.argv else 'cpu'
 tic=time.time()
 nr=0
 for fold in range(6):
  teacher=AudioMachine()
  teacher.load_state_dict(torch.load(f'models/speech_{fold}.pt',map_location='cpu',weights_only=True))
  teacher.eval().requires_grad_(False).to(dev)
  source=load(fold).to(dev)
  for s in range(fold+1,61,6):
   dest=R/f'said_{s}.npz'
   if dest.is_file():continue
   inp=R/f'run_{s}.npz'
   if not inp.is_file():continue
   bundle={}
   def decode(m):
    h=torch.from_numpy(m.reshape(-1,48))
    predicted=[teacher(source.out(t.to(dev)).reshape(-1,40,48)).argmax(1)for t in h.split(256)]
    return torch.cat(predicted).cpu().numpy()
   with np.load(inp)as data:
    for name in data:
     if name=='ix':continue
     h=data[name];shape=h.shape[:2]
     if name in ('wordsOnly','cluster10','noB'):
      u,v=np.unique(h.reshape(-1,48),axis=0,return_inverse=True)
      pred=decode(u)[v.reshape(-1)]
      nr+=len(u)
     else:
      pred=decode(h);nr+=len(pred)
     bundle[name]=pred.reshape(shape).astype('i1')
   # Additional read-only controls for the unmodified and unperturbed input.
   for q,x in [('noWrite',np.load(R/f'heard_{s}.npz')['reconstruction']),('mel',np.load(F/f'mel_{s}.npy'))]:
    bundle[q]=teacher(torch.tensor(x[300:],device=dev)).argmax(1).cpu().numpy()
   temp=dest.with_suffix('.tmp.npz')
   np.savez_compressed(temp,**bundle)
   os.replace(temp,dest)
   print(s,nr,round(time.time()-tic,2),dev,flush=True)
if __name__=='__main__':run()
