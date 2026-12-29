import sys,os,tempfile,hashlib,json,subprocess,shutil,time
from pathlib import Path
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for s in range(6101,6109):
 out=Path(f'raw/closed_frozen_{s}.npz')
 if out.exists():continue
 with tempfile.TemporaryDirectory() as td:
  t=Path(td)
  p={'closed_only.py':'run.py',f'data/closed_input_{s}.npz':'input.npz',f'models/closed_net_{s}.pt':'sensor.pt',f'models/closed_array_{s}.npz':'memory.npz'}
  for k,v in p.items():shutil.copyfile(k,t/v)
  check={v:sha(t/v) for v in p.values()}
  assert len(list(t.iterdir()))==4
  start=time.perf_counter()
  subprocess.run([sys.executable,'-I','-B','run.py'],cwd=t,check=True)
  assert all(sha(t/k)==v for k,v in check.items())
  shutil.copyfile(t/'response.npz',out)
  out.with_suffix('.json').write_text(json.dumps(dict(input=check,out=sha(out),seconds=time.perf_counter()-start),indent=2))
  print(s,out.stat().st_size,flush=True)

