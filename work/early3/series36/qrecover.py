# Fetch the public frozen checkpoint in the experiment directory. Never patch or overwrite the user's original file.
from qsource import *
def recover():
 dst=PATH/'model.safetensors'
 expected=json.loads((PATH/'source.json').read_text())['files']['model.safetensors']['lfs']
 assert expected['size']==SRC.stat().st_size
 if dst.exists() and digest(dst)==expected['sha256']:return
 block=16*1024*1024
 tmp=PATH/'transfer';tmp.mkdir(exist_ok=True)
 def get(j):
  p=tmp/f'{j:04}.part';lo=j*block;hi=min(lo+block,SRC.stat().st_size)-1
  if not p.exists()or p.stat().st_size!=hi-lo+1:
   buf=part('data',lo,hi)
   p.write_bytes(buf)
  with SRC.open('rb')as fp:
   fp.seek(lo)
   x=np.frombuffer(fp.read(hi-lo+1),'u1');y=np.frombuffer(p.read_bytes(),'u1')
   bad=np.flatnonzero(x!=y)
  print('block',j,len(bad),int(lo+bad[0]) if len(bad)else '-',flush=True)
  return p
 with ThreadPoolExecutor(3)as ex:paths=list(ex.map(get,range((SRC.stat().st_size+block-1)//block)))
 candidate=PATH/'official.download'
 with open(candidate,'wb')as f:
  for p in paths:f.write(p.read_bytes())
 sha=digest(candidate);print('official',sha,flush=True);assert sha==expected['sha256']
 os.replace(candidate,dst)
 for p in paths:p.unlink()
if __name__=='__main__':recover()
