import requests as rq,concurrent.futures as cf,re,pathlib as p,json,time
url=re.search('https://[^" ]+vitb_dist_vitG_384.pt',open('meta.md').read()).group().replace("\n","")
print(url,flush=True)
def fetch(pair):
 k,u=pair
 for _ in range(3):
  try:
   r=rq.get(u,headers={'Range':'bytes=0-999'}if k=='model'else{},stream=True,timeout=16)
   print(k,r.status_code,r.headers.get('Content-Range'),r.headers.get('Content-Length'),flush=True);r.raise_for_status()
   if k=='model':print(next(r.iter_content(10)));return
   if k.startswith('hf'):print(len(r.json()['siblings']),flush=True)
   p.Path(k).write_bytes(r.content);return
  except Exception as e:print(k,str(e)[:135],flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(5)as pool:list(pool.map(fetch,{'hf.json':'https://huggingface.co/api/datasets/yifengzhu-hf/LIBERO-datasets?blobs=true','hf2.json':'https://hf-mirror.com/api/datasets/yifengzhu-hf/LIBERO-datasets?blobs=true','model':url,'vj.zip':'https://codeload.github.com/facebookresearch/vjepa2/zip/refs/heads/main','lib.zip':'https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/zip/refs/heads/master'}.items()))


