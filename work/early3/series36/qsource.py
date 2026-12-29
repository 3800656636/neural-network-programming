# Public metadata and integrity checks only. Local original is never changed.
from pathlib import Path
import json,requests,hashlib,sys,os,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
PATH=Path('data/q3');PATH.mkdir(exist_ok=True)
SRC=Path('data/q3/model.safetensors')
REPO='Qwen/Qwen3-0.6B'
COMMIT='c1899de289a04d12100db370d81485cdf75e47ca'
BASE='https://huggingface.co/'+REPO+'/resolve/'+COMMIT+'/'
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def info():
 r=requests.get('https://huggingface.co/api/models/'+REPO+'/revision/'+COMMIT+'?blobs=true',timeout=20)
 r.raise_for_status();meta=r.json()
 assert meta['sha']==COMMIT
 d={a['rfilename']:a for a in meta['siblings']}
 (PATH/'source.json').write_text(json.dumps(dict(repo=REPO,commit=COMMIT,files=d),indent=1))
 def getfile(name):
  p=PATH/name
  if not p.exists():
   with requests.get(BASE+name,timeout=30)as response:
    response.raise_for_status();data=response.content
    assert len(data)==d[name]['size']
    if 'lfs'in d[name]:assert hashlib.sha256(data).hexdigest()==d[name]['lfs']['sha256']
    else:assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()==d[name]['blobId']
    p.write_bytes(data)
 for name in ['config.json','generation_config.json','tokenizer_config.json','tokenizer.json','LICENSE']:getfile(name)
 print('expected',d['model.safetensors']['lfs']['sha256'],'found',digest(SRC),flush=True)
def part(header,lo,hi):
 file=BASE+'model.safetensors'
 for i in range(4):
  try:
   with requests.get(file,headers={'Range':f'bytes={lo}-{hi}'},stream=True,timeout=25)as resp:
    resp.raise_for_status()
    assert resp.status_code==206 and resp.headers.get('Content-Range')==f'bytes {lo}-{hi}/1503300328',(resp.status_code,resp.headers.get('Content-Range'))
    b=resp.content
    assert len(b)==hi-lo+1
    return b
  except Exception as e:
   err=e;time.sleep(1+i)
 raise err
def check(j):
 a=j*93956271
 with SRC.open('rb')as f:
  f.seek(a);b=f.read(4096)
  c=part('check',a,a+4095)
 print('start',j,int(b==c),flush=True);return int(b==c)
if __name__=='__main__':
 if 'info'in sys.argv:info()
 if 'check'in sys.argv:
  with ThreadPoolExecutor(3)as ex:print(list(ex.map(check,range(16))))

