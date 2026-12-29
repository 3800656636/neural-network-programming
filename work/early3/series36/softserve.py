from private_eval import digest
import sys,tempfile,subprocess,hashlib,shutil,json,time
from pathlib import Path
def run():
 for s in range(6101,6109):
  out=Path(f'raw/soft_reply_{s}.npz')
  names={'softonly.py':'run.py',f'models/soft_state_{s}.npz':'state.npz',f'data/soft_access_{s}.npz':'access.npz'}
  for f in sorted(Path('models').glob(f'soft_{s}_*.pt')):
   for ext in ['.pt','.npz']:names[str(f.with_suffix(ext))]=f.stem.split('_')[-1]+ext
  assert len(names)==15
  hashes={v:digest(Path(p))for p,v in names.items()}
  if out.exists()and out.with_suffix('.json').exists()and json.loads(out.with_suffix('.json').read_text())['files']==hashes:continue
  with tempfile.TemporaryDirectory()as td:
   d=Path(td)
   for src,v in names.items():shutil.copyfile(src,d/v)
   assert len(list(d.iterdir()))==len(names)
   t=time.perf_counter()
   subprocess.run([sys.executable,'-I','-B','run.py'],cwd=d,check=True)
   assert all(digest(d/k)==v for k,v in hashes.items())
   shutil.copyfile(d/'predictions.npz',out)
   out.with_suffix('.json').write_text(json.dumps(dict(files=hashes,result=digest(out),seconds=time.perf_counter()-t),indent=2))
   print('served',s,out.stat().st_size,flush=True)
if __name__=='__main__':run()
