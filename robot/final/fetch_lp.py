import requests as r, zipfile, json, pathlib as p,concurrent.futures as cf,sys
dst=p.Path("final/asset")
def hf():
 for host in ['huggingface.co','hf-mirror.com']:
  try:
   q=r.get('https://'+host+'/api/datasets/Sylvest/LIBERO-plus?blobs=true',timeout=30)
   print('hf',q.status_code,flush=True)
   d=q.json();print(d['sha'],[(k['rfilename'],k.get('size')) for k in d['siblings']][:14],flush=True)
   (dst/'hf.json').write_text(json.dumps(d));return
  except Exception as e:print(str(e)[:130],flush=True)
def lp():
 file=dst/'plus.zip'
 if not file.exists():
  for i in range(3):
   try:
    with r.get('https://codeload.github.com/sylvestf/LIBERO-plus/zip/refs/heads/main',timeout=(10,75),stream=True)as q:
     print('codeload',q.status_code,q.headers.get('content-length'),flush=True);q.raise_for_status()
     with open(str(file)+'.part','wb')as f:
      for b in q.iter_content(1048576):f.write(b)
     with zipfile.ZipFile(str(file)+'.part')as z: print(z.comment,len(z.namelist()),flush=True)
     p.Path(str(file)+'.part').replace(file);break
   except Exception as e:print(str(e)[:130],flush=True)
 with zipfile.ZipFile(file) as z:
  (dst/'lp_commit').write_bytes(z.comment)
  print(z.namelist()[:10],flush=True)
  import collections
  print(collections.Counter('/'.join(n.split('/')[1:4])for n in z.namelist()).most_common(12))
  for n in z.namelist():
   k=n.split('/',1)[-1]
   if not k or n.endswith('/') or '..' in k or k.startswith('/') or ':' in k:continue
   if not k.startswith('libero/')and '/' in k:continue
   if '/init_files/' in k or '/bddl_files/' in k:
    if 'KITCHEN_SCENE3_' not in k and 'KITCHEN_SCENE4_' not in k and not k.endswith('.py'):continue
   f=p.Path('final/lp')/k
   if len(str(f.resolve()))>=255:f=p.Path('\\\\?\\'+str(f.resolve()))
   f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(z.read(n))
if __name__=='__main__':
 with cf.ThreadPoolExecutor(2)as pool:list(pool.map(lambda f:f(),[lp,hf]))
