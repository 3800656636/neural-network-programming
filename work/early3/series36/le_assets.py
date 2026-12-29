"""Acquire only the published LeWM Push-T configuration and tensor state, with independent digest."""
from pathlib import Path
import urllib.request,hashlib,json,time
d=Path('data/lewm');d.mkdir(exist_ok=True)
url='https://huggingface.co/quentinll/lewm-pusht/resolve/main/'
ref='48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607'
for f in ['config.json','weights.pt']:
 dest=d/f
 if dest.is_file():continue
 for j in ['','?download=true']:
  try:
   tmp=dest.with_suffix('.download')
   h=hashlib.sha256()
   with urllib.request.urlopen(url+f+j,timeout=110)as r,tmp.open('wb')as w:
    while b:=r.read(262144):
     w.write(b);h.update(b)
     if w.tell()>100000000:raise ValueError('unexpected length')
   print(f,h.hexdigest(),tmp.stat().st_size,flush=True)
   if f.endswith('.pt'):
    assert h.hexdigest()==ref
   else:print(json.loads(tmp.read_bytes()),flush=True)
   tmp.replace(dest)
   break
  except Exception as e:print(str(e)[:150],flush=True)
 assert dest.exists()
