"""Post hoc stability check for the specific archived hierarchy address 2.4.
Select by overlap on identical single-skill training windows only. Never use an exchange score for selection."""
import os,sys,json,shutil,hashlib
from pathlib import Path
base=Path(os.environ['NN'])
out=base/'outputs/address'
out.mkdir(exist_ok=True,parents=True)
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
 if p.exists():assert json.loads(p.read_text())==obj
 else:p.write_text(json.dumps(obj,indent=1))
def training(src,key):
 with np.load(src/(key+'.npz'))as f:
  mask=f['index'][:,0]<40
  return f['index'][mask],f['leaf'][mask].reshape(-1).astype(np.int64)//9
def mapping():
 old=base/'hierarchy'
 meta={'target':'2.4','support':'bowl and close, episodes 0..39','depth':2,'metric':'maximum Jaccard against archived training membership at same depth','archived_centers':sha(old/'centers.pt')}
 for name in ('original','replica'):
  folder=base/('work/phase1'if name=='original'else 'replica')/'runs/tree'
  h=np.zeros((20,20),dtype=np.int64)
  for task in ['bowl','close']:
   ix,a=training(old,task);iy,b=training(folder,task)
   assert np.array_equal(ix,iy) and len(a)==len(b)
   h+=np.bincount(20*a+b,minlength=400).reshape(20,20)
  assert h[7].sum()==212504
  j=h[7]/(h[7].sum()+h.sum(0)-h[7])
  i=int(j.argmax());path=f'{i//4+1}.{i%4+1}'
  meta[name]={'centers':sha(folder/'centers.pt'),'path':path,'jaccard':float(j[i]),'second':float(np.sort(j)[-2]),'intersection':int(h[7,i]),'new_count':int(h[:,i].sum()),'overlap_matrix':h.tolist()}
  print(name,path,j[i],np.sort(j)[-2],flush=True)
 save(out/'selection.json',meta)
def evaluate(name):
 scene=base/('replica'if name=='replica'else 'work/phase1')
 os.chdir(scene);sys.path[:0]=[str(scene),str(scene/'vjepa2'),str(scene/'lab')]
 import tree,exchange,torch
 work=base/'address-check'/name
 work.mkdir(exist_ok=True,parents=True)
 selected=json.loads((out/'selection.json').read_text())
 folder=scene/'runs/tree'
 centers=base/'hierarchy/centers.pt' if name=='archived' else folder/'centers.pt'
 assert sha(centers)==(selected['archived_centers'] if name=='archived'else selected[name]['centers'])
 shutil.copyfile(centers,work/'centers.pt')
 with np.load(folder/'cuts.npz')as q:np.savez(work/'cuts.npz',ix=q['ix'])
 tree.root=exchange.root=work
 if name=='archived':
  with torch.inference_mode():
   m=tree.frozen();tree.export(m,tree.gettree(m),'combo')
 else:shutil.copyfile(folder/'combo.npz',work/'combo.npz')
 exchange.NODES=[selected['target']if name=='archived' else selected[name]['path']]
 exchange.run()
 for ext in ['json','npz']:shutil.copyfile(work/('exchange.'+ext),out/(name+'.'+ext))
 print(name,json.loads((out/(name+'.json')).read_text())['reverse'],flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:evaluate(sys.argv[1])
 else:
  mapping()
  import subprocess
  for key in ['archived','original','replica']:
   subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),key],check=True)
