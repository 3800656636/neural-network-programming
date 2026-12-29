"""Fetch one public external camera and local robot records. Pin and check each file."""
from pathlib import Path
import requests, time,hashlib,json,concurrent.futures as cf
D=Path('lab/real')
info=json.loads((D/'droid_files.json').read_text())
def fetch(pair):
 i,f=pair;s=info['siblings'][i];size=s['size']
 name=s['rfilename'];path=D/f;sha=s.get('lfs',{}).get('sha256')
 def ok(b):
  return len(b)==size and (hashlib.sha256(b).hexdigest()==sha if sha else hashlib.sha1(('blob '+str(size)+'\0').encode()+b).hexdigest()==s['blobId'])
 if path.exists() and ok(path.read_bytes()):return
 def get(start):
  end=min(start+6000000,size)-1
  for k in range(6):
   try:
    ref=info['sha']if k%2==0 else 'main'
    url=f'https://huggingface.co/datasets/lerobot/droid_100/resolve/{ref}/{name}?download=true'
    r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(10,42))
    if r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}'and len(r.content)==end-start+1:return r.content
    if r.status_code==200 and size==len(r.content):return r.content[start:end+1]
    print(name,start,r.status_code,len(r.content),flush=True)
   except Exception as e:print(type(e).__name__)
   time.sleep(.5*k)
  raise OSError(name)
 with cf.ThreadPoolExecutor(max_workers=5)as pool:
  data=b''.join(pool.map(get,range(0,size,6000000)))
 assert ok(data)
 path.write_bytes(data)
 print('ok',name,size,flush=True)
if __name__=='__main__':
 for pair in [(4,'info.json'),(2,'robot.parquet'),(3,'episodes.parquet'),(6,'tasks.parquet'),(7,'camera.mp4')]:fetch(pair)

