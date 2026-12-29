from pathlib import Path
import shutil,tempfile,subprocess,sys,hashlib,json,os
def sig(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
files=['tick.py','runfrozen.py','data/camera.npz','data/compiled.npz']+[f'models/d6_{s}.pt'for s in [4101,4102,4103]]
with tempfile.TemporaryDirectory(dir='.') as t:
 root=Path(t)
 for folder in ['models','data','raw']:(root/folder).mkdir()
 for f in files:shutil.copy(f,root/f)
 provided={f:sig(root/f) for f in files}
 assert not any((root/'raw').iterdir())
 op=subprocess.Popen([sys.executable,'-B','-E','-s','runfrozen.py',*sys.argv[1:]],cwd=root,env={k:v for k,v in os.environ.items() if k.upper()!='PYTHONPATH'})
 while op.poll() is None:
  try:op.wait(3)
  except subprocess.TimeoutExpired:pass
  for f in (root/'raw').glob('tape_*.npz'):
   if 'temp' not in f.name and not (Path('raw')/f.name).exists():shutil.copy2(f,Path('raw')/f.name)
 if op.returncode!=0:raise RuntimeError(op.returncode)
 assert all(sig(root/f)==sha for f,sha in provided.items())
 for f in (root/'raw').glob('tape_*.npz'):shutil.copy2(f,Path('raw')/f.name)
 Path('summary/frozen_inputs.json').write_text(json.dumps(provided,indent=1))
