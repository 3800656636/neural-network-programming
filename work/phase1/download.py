import requests as rq,concurrent.futures as cf,pathlib as p,json,time,hashlib,sys,os,random
hf=json.load(open('hf.json'))
tasks={'close':'libero_90/KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_demo','bowl':'libero_90/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_demo','combo':'libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo','open':'libero_90/KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet_demo','cup':'libero_90/KITCHEN_SCENE3_put_the_moka_pot_on_the_stove_demo','stove':'libero_90/KITCHEN_SCENE3_turn_on_the_stove_demo','cupcombo':'libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo'}
def download(key):
 if key=='model':
  size=1664223428;sha=None;urls=['https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt'];dest=p.Path('weights/vjepa2_1_vitb_dist_vitG_384.pt')
 else:
  entry=next(x for x in hf['siblings'] if x['rfilename']==tasks[key]+'.hdf5')
  size=entry['size'];sha=entry['lfs']['sha256'];dest=p.Path('data/'+key+'.hdf5')
  urls=[f"https://{host}/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{rev}/{entry['rfilename']}?download=true"for rev in [hf['sha'],'main']for host in ('huggingface.co','hf-mirror.com')]
 if dest.exists():
  assert dest.stat().st_size==size
  return
 folder=dest.parent/(key+'-chunks');folder.mkdir(exist_ok=True)
 step=8000000
 def get(i):
  j=min(i+step,size)-1;f=folder/str(i)
  if f.exists()and f.stat().st_size==j-i+1:return f
  for k in range(9):
   try:
    u=urls[k%len(urls)]
    with rq.get(u,headers={'Range':f'bytes={i}-{j}'},timeout=(10,35),stream=True) as r:
     assert r.status_code==206 and r.headers.get('content-range')==f'bytes {i}-{j}/{size}',(r.status_code,r.headers.get('content-range'))
     b=r.content;assert len(b)==j-i+1
    f.write_bytes(b);return f
   except Exception as e:
    if i==0 or k in [3,7]:print(key,i,k,str(e).split('?')[0][:130],flush=True)
    time.sleep(.5+random.random()*2)
  raise RuntimeError(i)
 t=time.time()
 with cf.ThreadPoolExecutor(7)as pool,open(str(dest)+'.partial','wb')as o:
  h=hashlib.sha256()
  for n,f in enumerate(pool.map(get,range(0,size,step))):
   b=f.read_bytes();o.write(b);h.update(b)
   if not n%12:print(key,n*8,'MB',int(time.time()-t),flush=True)
 assert not sha or sha==h.hexdigest()
 print('done',key,h.hexdigest(),flush=True)
 os.rename(str(dest)+'.partial',dest)
 for i in range(0,size,step):(folder/str(i)).unlink()
 folder.rmdir()
if __name__=='__main__':
 for key in sys.argv[1:]:download(key)

