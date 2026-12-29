import tarfile,io,pathlib
from pathlib import Path
n=0
with tarfile.open('data/data_aishell.gz','r|gz',bufsize=2**20)as ar:
 for m in ar:
  if not m.name.endswith('.tar.gz'):continue
  out=Path('data/aishell')/Path(m.name).name.split('.')[0]
  out.mkdir(exist_ok=True)
  c=0
  with tarfile.open(fileobj=io.BytesIO(ar.extractfile(m).read()),mode='r|gz') as w:
   for t in w:
    if not t.name.endswith('.wav'):continue
    (out/Path(t.name).name).write_bytes(w.extractfile(t).read());c+=1
    if c==60:break
  n+=1;print(n,out,c,flush=True)
  if n==40:break
