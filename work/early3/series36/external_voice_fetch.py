"""Public, speech-only benchmark. No repository code is imported or unpacked."""
import urllib.request,zipfile,time,hashlib,json
from pathlib import Path
base='https://codeload.github.com/soerenab/AudioMNIST/zip/refs/heads/'
dest=Path('data/AudioMNIST.zip')
def check(path,url,digest):
 with zipfile.ZipFile(path)as z:
  selected=[info for info in z.infolist()if info.filename.lower().endswith('.wav')]
  assert len(selected)==30000
  assert sum(i.file_size for i in selected)<4_000_000_000
  assert max(i.file_size for i in selected)<2000000
  return dict(url=url,sha256=digest,count=len(selected),commit=z.comment.decode(),bytes=path.stat().st_size)
def run():
 if dest.exists():return
 buf=dest.with_suffix('.download')
 for suffix in ['master','main']:
  t=time.time()
  try:
   with urllib.request.urlopen(base+suffix,timeout=145)as r,buf.open('wb')as f:
    h=hashlib.sha256()
    print(suffix,r.status,r.headers.get('Content-Length'),flush=True)
    n=0
    while True:
     b=r.read(1024*512)
     if not b:break
     if f.tell()>3000000000:raise RuntimeError('unexpected data size')
     h.update(b);f.write(b)
     if f.tell()//(32*2**20)>n:
      n+=1
      print(round(f.tell()/1048576),round(time.time()-t),flush=True)
   ref=check(buf,base+suffix,h.hexdigest())
   buf.replace(dest)
   Path('summary/audio60_source.json').write_text(json.dumps(ref,indent=2))
   print(ref,flush=True)
   return
  except Exception as e:print(type(e).__name__,str(e),flush=True)
 raise RuntimeError('Archive unavailable')
if __name__=='__main__':run()
