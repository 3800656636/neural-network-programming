from private_eval import digest
import sys,tempfile,subprocess,hashlib,shutil,json,time
from pathlib import Path
def run(s):
 out=Path(f'raw/play30_{s}.npz')
 names={'thirty_only.py':'run.py',f'models/pack30_{s}.npz':'pack.npz','frozen_numpy.py':'frozen_numpy.py'}
 hashes={v:digest(Path(p))for p,v in names.items()}
 if out.exists()and out.with_suffix('.json').exists()and json.loads(out.with_suffix('.json').read_text())['files']==hashes:return
 with tempfile.TemporaryDirectory()as td:
  d=Path(td)
  for src,v in names.items():shutil.copyfile(src,d/v)
  assert len(list(d.iterdir()))==3
  t=time.perf_counter()
  subprocess.run([sys.executable,'-I','-B','-c',"import sys;sys.path.insert(0,'.');import run;run.run()"],cwd=d,check=True)
  assert all(digest(d/k)==v for k,v in hashes.items())
  shutil.copyfile(d/'reply.npz',out)
  out.with_suffix('.json').write_text(json.dumps(dict(files=hashes,result=digest(out),seconds=time.perf_counter()-t),indent=2))
  print(s,out.stat().st_size,flush=True)
if __name__=='__main__':
 for s in ([int(v)for v in sys.argv[1:]]or list(range(6201,6209))):run(s)
