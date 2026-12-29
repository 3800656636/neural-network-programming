"""Public LeRobot DROID 1.0.1 sample for independent, offline evaluation.
Full sha256 pinned at public tree hashes. Range requests for resumable, bounded RAM transfer.
"""
from registry import *
import time,requests,sys,concurrent.futures as cf
X=D/'droid2';X.mkdir(parents=True,exist_ok=True)
ref=read(P/'fresh_droid.json')
F={'meta':'meta/episodes','robot':'data','cam':'videos/observation.images.exterior_1_left','side':'videos/observation.images.exterior_2_left','hand':'videos/observation.images.wrist_left'}
def meta(key,idx):
 sub=F[key]+'/chunk-000'
 uri='https://huggingface.co/api/datasets/'+ref['origin']+'/tree/'+ref['version']+'/'+sub+'?limit='+str(idx+2)
 for n in range(5):
  try:
   r=requests.get(uri,timeout=15);r.raise_for_status()
   a=r.json()[idx]
   assert a['path'].startswith(sub+f'/file-{idx:03d}.')
   return a
  except Exception as e:print(key,str(e)[:100],flush=True);time.sleep(n+1)
 raise OSError(sub)
def get(key,idx=0):
 d=meta(key,idx);size=d['size'];name=d['path'];digest=d['lfs']['oid']
 path=X/(key+str(idx)+Path(name).suffix)
 save(X/(key+str(idx)+'.json'),d)
 if path.exists()and sha(path)==digest:return
 step=4*1024*1024;tm=time.time()
 def part(start):
  end=min(start+step,size)-1;out=X/(path.name+'.block'+str(start))
  if out.exists()and out.stat().st_size==end-start+1:return out
  err=''
  for n in range(9):
   rev=ref['version']if n%3!=1 else 'main'
   url='https://huggingface.co/datasets/'+ref['origin']+'/resolve/'+rev+'/'+name+['?download=true','?download=true',''][n%3]
   try:
    with requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(15,53),stream=True)as r:
     assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {start}-{end}/{size}',(r.status_code,r.headers.get('Content-Range'))
     tmp=out.with_suffix(out.suffix+'.partial')
     with tmp.open('wb')as f:
      for b in r.iter_content(262144):f.write(b)
     assert tmp.stat().st_size==end-start+1
     tmp.replace(out);return out
   except Exception as e:err=type(e).__name__+' '+str(e)[:130]
   time.sleep(.4*n)
  raise OSError((start,err))
 print('start',name,size,flush=True)
 with cf.ThreadPoolExecutor(max_workers=3)as pool:
  parts=list(pool.map(part,range(0,size,step)))
 with path.open('wb')as f:
  for a in parts:f.write(a.read_bytes())
 assert sha(path)==digest,path
 for a in parts:a.unlink()
 print('ok',key,idx,size,round(time.time()-tm,1),flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  k,_,num=arg.partition(':');get(k,int(num or '0'))

