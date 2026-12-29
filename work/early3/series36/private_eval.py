import sys,tempfile,subprocess,hashlib,shutil,json,time
from pathlib import Path
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 for s in range(6101,6109):
  out=Path(f'raw/private_reply_{s}.npz')
  names={'private_only.py':'run.py',f'models/private_exec_{s}.pt':'machine.pt',f'models/private_state_{s}.npz':'state.npz',f'models/private_codes_{s}.npz':'program.npz',f'data/private_access_{s}.npz':'access.npz'}
  hashes={v:digest(Path(p)) for p,v in names.items()}
  if out.exists()and out.with_suffix('.json').is_file()and json.loads(out.with_suffix('.json').read_text())['files']==hashes:continue
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)
   for p,v in names.items():shutil.copyfile(p,folder/v)
   assert len(list(folder.iterdir()))==len(names)
   t=time.perf_counter()
   subprocess.run([sys.executable,'-I','-B','run.py'],cwd=folder,check=True)
   assert all(digest(folder/f)==v for f,v in hashes.items())
   shutil.copyfile(folder/'reply.npz',out)
   out.with_suffix('.json').write_text(json.dumps(dict(files=hashes,result=digest(out),seconds=time.perf_counter()-t),indent=1))
   print('sealed',s,flush=True)
if __name__=='__main__':run()
