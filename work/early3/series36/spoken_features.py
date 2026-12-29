# Public human speech recordings. All transforms performed per utterance. No test speaker statistics are fit.
from pathlib import Path
import numpy as np,io,zipfile,wave,hashlib,csv
def compute(samples):
 x=samples.astype('float32')/32768
 x=x-x.mean()
 x=np.concatenate([x[:1],x[1:]-.955*x[:-1]])
 f=200;hop=80
 padded=np.pad(x,(100,100))
 frames=np.lib.stride_tricks.sliding_window_view(padded,f)[::hop,:]
 xp=np.square(abs(np.fft.rfft(frames*np.hanning(f)[None],n=256)))@M.T
 y=np.log(xp+.0000001)
 y=(y-y.mean())/max(y.std(),.001)
 # Utterance-wise duration normalization.
 t=np.linspace(0,len(y)-1,48)
 a=t.astype(int);b=(a+1).clip(max=len(y)-1)
 return ((1-(t-a))[:,None]*y[a]+(t-a)[:,None]*y[b]).T.astype('float32')
def run():
 global M
 hz=np.linspace(0,4000,129)
 knots=700*(10**np.linspace(np.log10(1+60/700),np.log10(1+4000/700),42)-1)
 lo,mid,hi=knots[:-2,None],knots[1:-1,None],knots[2:,None]
 M=np.maximum(0,np.minimum((hz-lo)/(mid-lo),(hi-hz)/(hi-mid)))
 M=M/np.maximum(M.sum(1,keepdims=True),.0001)
 with zipfile.ZipFile('data/spoken.zip')as f:
  names=sorted([k for k in f.namelist() if k.endswith('.wav')])
  out=[];keys=[];dig=[];spk=[];ord=[];counts=[];hashes=[]
  for k in names:
   raw=f.read(k);key=Path(k);d,s,i=key.stem.split('_')
   with wave.open(io.BytesIO(raw))as w:
    assert w.getsampwidth()==2 and w.getframerate()==8000 and w.getnchannels()==1
    x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')
   out.append(compute(x));keys.append(key.name);dig.append(int(d));spk.append(s);ord.append(int(i));counts.append(len(x))
   hashes.append(hashlib.sha256(raw).hexdigest())
  names,s=np.unique(spk,return_inverse=True)
  z=np.array(out)
  assert len(z)==3000 and np.isfinite(z).all()
  dup=[str(k)for k in set(hashes) if len(set(s[j]for j,v in enumerate(hashes) if v==k))>1]
  assert len(dup)==0,dup
  print(names,z.shape,np.bincount(s),len(set(hashes)))
  np.savez_compressed('data/speech.npz',mel=z,id=keys,target=dig,speaker=s,speakers=names,instance=ord,length=counts)
if __name__=='__main__':run()
