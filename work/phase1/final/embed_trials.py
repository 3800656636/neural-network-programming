"""Encode sensor streams. The physical scoring directory is deliberately not read."""
from guidance import *
from encode import batch,encoder
from prepare import project
def features(n,p,f):
 a=np.ascontiguousarray(np.stack(f).reshape(-1,2,128,128,3))
 return torch.cat([project(batch(n,a[i:i+12]).half().float(),p).half()for i in range(0,len(a),12)]).cpu().numpy()
def fresh(n,p,kind):
 for k in kind:
  out=D/f'fresh_{k}.npz'
  if out.exists():continue
  items=[]
  for i in range(24):
   with np.load(D/f'fresh/{k}{i}.npz')as q:items.append(np.concatenate([q['wide'].reshape(3,2,128,128,3),q['near']]))
  z=features(n,p,items).reshape(-1,5,144,128)
  np.savez(out,x=z);print(k,z.shape,flush=True)
def grip(n,p,k,split):
 dest=D/f'grip_{k}_{split}.npz'
 files=list(sorted((D/'grip'/split).glob(k+'_*.npz')))
 if dest.exists()and len(np.load(dest)['ids'])==len(files):return
 out=[];ids=[]
 for j in range(0,len(files),16):
  items=[]
  for f in files[j:j+16]:
   with np.load(f)as t:
    items.append(np.concatenate([t['observe'],t['future'],t['opened']]))
    ids.append(f.stem)
  z=features(n,p,items).reshape(-1,7,144,128);out.append(z)
 table=np.concatenate(out);np.savez(dest,x=table,ids=ids)
 print(dest,table.shape,flush=True)
@torch.inference_mode()
def main(args):
 n=encoder();p=torch.load('weights/project.pt',weights_only=True,map_location='cuda')
 if 'fresh'in args:fresh(n,p,['cup','pan','bowl'])
 for a in args:
  if a!='fresh':grip(n,p,*a.split('/'))
if __name__=='__main__':main(sys.argv[1:])
