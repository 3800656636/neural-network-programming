"""Pure text-to-cluster graph matching, then a separate guided baseline. No target annotations read."""
from voice_search import *
from pathlib import Path
from frozen_numpy import dense
F=Path('data/audio60');R=Path('raw/audio60')
def fold(s):return (s-1)%6
modes=['self','random','mel']
def item(s,kind):
 if kind=='mel':return np.load(F/f'mel_{s}.npy')
 return np.load(R/f'heard_{s}.npz')[kind]
def source(s,kind):
 h=fold(s)
 if kind=='mel':return np.load(f'data/voiceArrays_{h}.npz')['A']
 return np.load(f'raw/voiceNative_{h}.npz')['A' if kind=='self'else 'A_start']

def graph_align():
 tic=time.time()
 for kind in modes:
  dest=R/f'textOnly_{kind}.npz'
  if dest.exists():continue
  mats=[];assoc=[];centers=[]
  for s in range(1,61):
   out=R/f'partition_{s}_{kind}.npz'
   if not out.exists():
    x,ids,C=cluster(item(s,kind),482100+s*100)
    d=cdist(x[:300],C)
    d[ids[:300,None]!=np.arange(10)[None,:]]=np.inf
    rep=d.argmin(0)
    assert np.isfinite(d.min(0)).all()
    np.savez_compressed(out,graph=cdist(C,C),ids=ids,centroid=rep,n=np.bincount(ids[:300]))
   with np.load(out)as m:
    mats.append(m['graph']);assoc.append(m['ids']);centers.append(m['centroid'])
   if s%10==0:print(kind,s,round(time.time()-tic),flush=True)
  # Only graph matrices from 300 discovery utterances, before retrieving any feedback.
  z=match(np.stack(mats))
  np.savez_compressed(dest,ids=assoc,centroid=centers,**z)
  print('locked',kind,round(time.time()-tic,2),flush=True)

def anchor_sets():
 for name in modes:
  for group in range(6):
   dest=R/f'aided_{name}_{group}.npz'
   if dest.exists():continue
   mats=[];ids=[];annotations=[];src=[]
   for s in range(group*10+1,group*10+11):
    d=np.load(R/f'partition_{s}_{name}.npz')
    mats.append(d['graph'])
    ids.append(d['ids'])
    annotations.append(np.load(R/f'teach_{s}.npz')['natural_self'])
    y=np.load(f'raw/voicePseudo_{fold(s)}.npz')['exact4_0']
    f=source(s,name).astype(float).reshape(len(y),-1)
    u=unit(f-f.mean(0))
    c=np.stack([u[y==i].mean(0)for i in range(10)])
    src.append(cdist(c,c))
   q=match(np.stack(mats),np.stack(src),np.stack(ids),np.stack(annotations))
   a=np.load(R/f'textOnly_{name}.npz')['candidates'][:,group*10:group*10+10,0]
   assert np.array_equal(a,q['candidates'][:4,:,0])
   np.savez_compressed(dest,**q)
   print('guided',name,group,flush=True)

if __name__=='__main__':
 if 'guided'in sys.argv:anchor_sets()
 else:graph_align()
