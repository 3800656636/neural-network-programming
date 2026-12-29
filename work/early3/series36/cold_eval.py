from private_eval import digest
import sys,tempfile,subprocess,hashlib,shutil,json,time
from pathlib import Path
def run():
 for s in range(6101,6109):
  out=Path(f'raw/cold_reply_{s}.npy')
  names={'cold_only.py':'run.py',f'models/soft_state_{s}.npz':'state.npz',f'data/soft_access_{s}.npz':'access.npz',f'models/soft_{s}_centroid.pt':'net.pt',f'models/coldmem_{s}.npz':'book.npz'}
  hashes={v:digest(Path(p))for p,v in names.items()}
  if out.exists()and out.with_suffix('.json').exists()and json.loads(out.with_suffix('.json').read_text())['files']==hashes:continue
  with tempfile.TemporaryDirectory()as td:
   d=Path(td)
   for src,v in names.items():shutil.copyfile(src,d/v)
   assert len(list(d.iterdir()))==len(names)
   t=time.perf_counter()
   subprocess.run([sys.executable,'-I','-B','-c',"import sys;sys.path.insert(0,'.');import run;run.run()"],cwd=d,check=True)
   assert all(digest(d/k)==v for k,v in hashes.items())
   shutil.copyfile(d/'reply.npy',out)
   shutil.copyfile(d/'safety.npy',out.with_name('cold_safety_'+str(s)+'.npy'))
   out.with_suffix('.json').write_text(json.dumps(dict(files=hashes,result=digest(out),seconds=time.perf_counter()-t),indent=2))
   print(s,out.stat().st_size,flush=True)
if __name__=='__main__':run()

