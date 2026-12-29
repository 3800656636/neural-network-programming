import urllib.request, zipfile, time,hashlib
from pathlib import Path
url='https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/heads/master'
dest=Path('data/spoken.zip')
if not dest.exists():
 tmp=Path('data/spoken.part')
 with urllib.request.urlopen(url,timeout=160) as r,tmp.open('wb') as f:
  while True:
   buf=r.read(65536)
   if not buf:break
   f.write(buf)
   if f.tell()%1048576==0:print(f.tell(),flush=True)
 with zipfile.ZipFile(tmp) as z:
  assert z.testzip() is None and sum(k.endswith('.wav')for k in z.namelist())==3000
 tmp.replace(dest)
with zipfile.ZipFile(dest) as z:
 rev=z.comment.decode()
 print(rev,len(z.namelist()),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
 Path('summary/spoken_source.txt').write_text(url+'\n'+rev+'\n'+hashlib.sha256(dest.read_bytes()).hexdigest())

