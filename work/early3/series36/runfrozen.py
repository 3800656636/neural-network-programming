# This file and tick.py are the whole runner. They can execute with no compiler, simulator, labels or training data.
import numpy as np,time,torch,sys
from pathlib import Path
from tick import load_machine,execute
torch.set_num_threads(2)
@torch.inference_mode()
def run(modes):
 program=np.load('data/compiled.npz')
 lens=np.load('data/camera.npz')
 for s in [4101,4102,4103]:
  net=load_machine(s)
  for mode in modes:
   for k in program.files:
    if mode!='fact' and k not in ['multi','single','binding','noise','bounce5','decay','nested','long','reverse']:continue
    dst=Path('raw')/f'tape_{s}_{mode}_{k}.npz'
    if dst.exists():continue
    t=time.time()
    im=torch.from_numpy(lens[k]);p=torch.from_numpy(program[k])
    init,seq=execute(net,im,p,256,mode)
    arr=seq.numpy()
    # Save only active ticks in row order for each case. Retain timeout count.
    end=arr[:,:,4].astype(bool)
    total=np.where(end.any(0),end.argmax(0)+1,len(end))
    valid=np.arange(len(end))[:,None]<total[None]
    tmp=dst.with_suffix('.temp.npz')
    np.savez_compressed(tmp,initial=init.numpy(),total=total,records=arr.transpose(1,0,2)[valid.T])
    tmp.replace(dst)
    print(s,mode,k,len(end),int((~end.any(0)).sum()),round(time.time()-t,3),flush=True)
if __name__=='__main__':run(sys.argv[1:] or ['fact','joint','auto'])
