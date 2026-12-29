"""Only the four LIBERO-90 single-object primitives. No paired task demonstration."""
from registry import *
import collections,time,sys,concurrent.futures as cf
BD=D/'basket';BD.mkdir(exist_ok=True)
BK=('soup','cheese','tomato','ketchup')
names=('alphabet_soup','cream_cheese_box','tomato_sauce','ketchup')
bodies=('alphabet_soup_1','cream_cheese_1','tomato_sauce_1','ketchup_1')
goal='LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket'
def single(k):
 return f'LIVING_ROOM_SCENE1_pick_up_the_{names[BK.index(k)]}_and_put_it_in_the_basket'
def bddl(k):
 return native/'bddl_files'/('libero_10'if k=='pair'else 'libero_90')/((goal if k=='pair'else single(k))+'.bddl')
def init(k):
 return native/'init_files'/('libero_10'if k=='pair'else 'libero_90')/((goal if k=='pair'else single(k))+'.pruned_init')
def metadata():
 hf=read(Path('hf.json'))
 assert hf['sha']=='f13aa24a3da8c43c7225569f28c562979fa0e35a'
 entries=[]
 for k in BK:
  item=next(r for r in hf['siblings']if r['rfilename']=='libero_90/'+single(k)+'_demo.hdf5')
  entries.append(dict(key=k,name=item['rfilename'],sha=item['lfs']['sha256'],size=item['size']))
 for k in (*BK,'pair'):assert bddl(k).exists()and init(k).exists(),k
 return dict(origin='yifengzhu-hf/LIBERO-datasets',ref=hf['sha'],entries=entries,
             sources={k:[sha(bddl(k)),sha(init(k))]for k in (*BK,'pair')})
def get(plan,item):
 import requests
 k=item['key'];size=item['size']
 path=BD/(k+'.hdf5')
 if path.exists():
  assert sha(path)==item['sha'];return
 print('starting',k,size,flush=True)
 stride=6*1024*1024;tm=time.time()
 def part(i):
  out=BD/(k+'.piece'+str(i));end=min(i+stride,size)-1
  if out.exists()and out.stat().st_size==end-i+1:return out
  for j in range(10):
   version=plan['ref']if j%3<2 else 'main'
   url='https://huggingface.co/datasets/'+plan['origin']+'/resolve/'+version+'/'+item['name']+(''if j%3==1 else '?download=true')
   try:
    with requests.get(url,headers={'Range':f'bytes={i}-{end}'},stream=True,timeout=(15,60)) as r:
     assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {i}-{end}/{size}',r.status_code
     tmp=out.with_suffix(out.suffix+'.tmp')
     with tmp.open('wb')as f:
      for data in r.iter_content(262144):f.write(data)
     assert tmp.stat().st_size==end-i+1
     tmp.replace(out);return out
   except Exception as e:
    if j in (3,7,9):print('retry',k,i,j,type(e).__name__,str(e)[:100],flush=True)
    time.sleep(min(12,1+j))
  raise IOError(k+str(i))
 with cf.ThreadPoolExecutor(max_workers=3)as pool:parts=list(pool.map(part,range(0,size,stride)))
 tmp=path.with_suffix('.received')
 with tmp.open('wb')as f:
  for p in parts:f.write(p.read_bytes())
 assert sha(tmp)==item['sha']
 tmp.replace(path)
 for p in parts:p.unlink()
 print('verified',k,round(time.time()-tm,1),flush=True)
def run():
 a=metadata();path=P/'basket_sources.json'
 if path.exists():assert read(path)==a
 else:save(path,a)
 if 'download'in sys.argv:
  for item in a['entries']:get(a,item)
 print('basket inventory',sha(path),flush=True)
if __name__=='__main__':run()
