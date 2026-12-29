import io,sys,requests as rq,time,random,pathlib as p,zipfile,collections,concurrent.futures as cf,hashlib,json,os
D=p.Path('final/asset')
info=json.loads((D/'hf.json').read_text())
entry=next(k for k in info['siblings']if k['rfilename']=='assets.zip')
size=entry['size']
urls=[f"https://{h}/datasets/Sylvest/LIBERO-plus/resolve/{r}/assets.zip?download=true"for h in ('huggingface.co','hf-mirror.com')for r in (info['sha'],'main')]
class Z(io.RawIOBase):
 def __init__(self):self.pos=0;self.step=8000000;self.last=None;self.data=None
 def seek(self,i,whence=0):
  self.pos=[i,self.pos+i,size+i][whence];return self.pos
 def tell(self):return self.pos
 def seekable(self):return True
 def readable(self):return True
 def piece(self,k):
  i=k*self.step;j=min(size-1,i+self.step-1);f=D/f'part{k}'
  if f.exists()and f.stat().st_size==j-i+1:return f
  for u in range(10):
   try:
    url=urls[u%4]
    with rq.get(url,stream=True,headers={'Range':f'bytes={i}-{j}'},timeout=(12,55))as r:
     assert r.status_code==206 and r.headers.get('content-range')==f'bytes {i}-{j}/{size}',(r.status_code,r.headers.get('content-range'))
     b=r.content;assert len(b)==j-i+1
    f.write_bytes(b);return f
   except Exception as e:print(k,u,str(e).split('?')[0][:126],flush=True);time.sleep(.5+random.random()*2)
  raise IOError(k)
 def read(self,n=-1):
  end=min(size,self.pos+n)if n>=0 else size;b=[]
  while self.pos<end:
   k,r=divmod(self.pos,self.step)
   if self.last!=k:self.data=self.piece(k).read_bytes();self.last=k
   z=min(end-self.pos,self.step-r);b.append(self.data[r:r+z]);self.pos+=z
  return b''.join(b)
def scan():
 with zipfile.ZipFile(Z())as z:
  a=[dict(n=f.filename,s=f.file_size,c=f.compress_size,o=f.header_offset,crc=f.CRC)for f in z.infolist() if not f.is_dir()]
  (D/'index.json').write_text(json.dumps(a))
  print('files',len(a),a[:2])
  for l in [1,2,3,4]:
   c=collections.Counter()
   for f in a:c['/'.join(f['n'].split('/')[:l])]+=f['c']
   print([(k,int(s/1e6))for k,s in c.most_common(14)])
if __name__=='__main__'and len(sys.argv)==1:scan()
