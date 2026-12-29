import sys,itertools,json
from pathlib import Path
from demo_export import folder
sys.path.insert(0,str(folder.resolve()))
from demo_student import *
@torch.inference_mode()
def review():
 torch.set_num_threads(3);m,s=load('cpu')
 z=torch.as_tensor(np.load(folder/'wrist80_first19.npz')['x'],dtype=torch.float)
 ix=torch.arange(16)[:,None]+torch.arange(3)
 reference=np.load('lab/record/student_pred.npy')[:16]
 assert (reference[:,0]==80).all()
 out=[]
 for wrong in (False,True):
  for n in (1,2):
   for k,axes in enumerate(itertools.combinations(range(1,4),n)):
    f,labels,sites=query(m,s,z[ix],axes,wrong)
    e=score(f,z[3:19]).numpy()
    b=18*int(wrong)
    if n==1:
     true=(reference[:,b+2+k]>0).astype(int)
    else:true=reference[:,b+8+4*k:b+12+4*k].argmin(1)
    out.append(dict(wrong=wrong,axes=axes,count=16,matches=int((true==e.argmin(1)).sum()),minimum_separation=float((np.sort(e)[:,1]-e.min(1)).min())))
 print('CPU vs CUDA',sum(x['matches']for x in out),sum(x['count']for x in out))
 Path('lab/record/portable.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':review()
