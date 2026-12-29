from stats36 import *
import zipfile,io,wave,time
from scipy.signal import resample_poly
import spoken_features
F=Path('data/audio60');R=Path('raw/audio60')
F.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
subjects=range(1,61)
def fold(s):return (s-1)%6
def params():
 hz=np.linspace(0,4000,129)
 knots=700*(10**np.linspace(np.log10(1+60/700),np.log10(1+4000/700),42)-1)
 lo,mid,hi=knots[:-2,None],knots[1:-1,None],knots[2:,None]
 mat=np.maximum(0,np.minimum((hz-lo)/(mid-lo),(hi-hz)/(hi-mid)))
 spoken_features.M=mat/np.maximum(mat.sum(1,keepdims=True),.0001)
def decode(f,name):
 raw=f.read(name)
 with wave.open(io.BytesIO(raw),'rb')as w:
  assert w.getsampwidth()==2 and w.getnchannels()==1,w.getparams()
  hz=w.getframerate();b=w.readframes(w.getnframes())
  x=np.frombuffer(b,dtype='<i2')
  if hz!=8000:
   g=int(np.gcd(hz,8000))
   x=resample_poly(x.astype('f'),8000//g,hz//g)
 return spoken_features.compute(x),hashlib.sha256(b).hexdigest(),hz,len(x)

def organize():
 params();tic=time.time();rows=[]
 dig=set()
 with zipfile.ZipFile('data/spoken.zip')as f:
  for name in f.namelist():
   if name.endswith('.wav'):
    with wave.open(io.BytesIO(f.read(name))) as w:
     dig.add(hashlib.sha256(w.readframes(w.getnframes())).hexdigest())
 used=set()
 with zipfile.ZipFile('data/AudioMNIST.zip')as f:
  sounds=[v for v in f.namelist()if v.lower().endswith('.wav')]
  assert len(sounds)==30000
  for s in subjects:
   arr=sorted(n for n in sounds if Path(n).parent.name==f'{s:02d}')
   assert len(arr)==500
   order=np.random.default_rng(260071+s).permutation(500)
   xi=[];yi=[];hashes=[];rates=[];size=[]
   for i in order:
    name=arr[i];d,sp,_=map(int,Path(name).stem.split('_'))
    assert sp==s
    x,h,hz,n=decode(f,name)
    xi.append(x);yi.append(d);hashes.append(h);rates.append(hz);size.append(n)
   assert np.isfinite(xi).all() and (np.bincount(yi)==50).all()
   overlap=len(set(hashes)&dig);different=len(set(hashes)&used)
   used.update(hashes)
   same=len(set(hashes[:300])&set(hashes[300:]))
   rows.append(dict(speaker=s,listener=fold(s),items=len(xi),test=200,rateMin=min(rates),rateMax=max(rates),samplesMin=min(size),samplesMax=max(size),sourceOverlap=overlap,priorSpeakerOverlap=different,testOverlap=same,unique=len(set(hashes))))
   np.save(F/f'mel_{s}.npy',np.stack(xi))
   np.savez_compressed(F/f'keeper_{s}.npz',hashes=np.array(hashes),digit=yi,index=order)
   if s%5==0:print(s,round(time.time()-tic,2),rows[-1],flush=True)
 write('summary/X_audio60.csv',rows)
def laws():
 # Generate completely new programs relative to both preceding panels.
 names=np.array(list('零一二三四五六七八九'))
 seen=set()
 for p in ('voiceATruth','voiceProgramTruth'):
  with np.load(f'data/{p}.npz')as f:seen.update(map(tuple,f['T'].reshape(-1,10)))
 rng=np.random.default_rng(2601789)
 tables=[]
 for j in range(128):
  line=[]
  for b in range(2):
   while True:
    a=rng.permutation(10)
    if tuple(a) not in seen and (b==0 or (line[0]!=a).all()):break
   line.append(a);seen.add(tuple(a))
  tables.append(line)
 T=np.array(tables)
 G=rng.random((128,10)).argsort(1)<5
 cmd=np.array([['若'+names[a]+'则'+names[b]for a,b in enumerate(row)]for row in T.reshape(-1,10)]).reshape(T.shape)
 np.savez_compressed(F/'requests.npz',terms=names,branches=np.array([names[u]for u in G]),cmd=cmd)
 np.savez_compressed(F/'rulekey.npz',op=T,condition=G)
 print(T.shape,len(seen))
if __name__=='__main__':
 laws()
 if (Path('data/AudioMNIST.zip')).exists():organize()
