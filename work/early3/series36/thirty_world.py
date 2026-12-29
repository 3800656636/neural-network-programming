"""Thirty meaningful clock motions in one of eleven worlds; no per-word labels exported to the solver."""
from stats36 import *
where=Path('data/words30')
def texts():
 place=['赤湾','明岛','松原','溪口','白沙','远山','望海','青草','归林','北港','中城']
 return np.array([a+'·'+b+'向'+c+'点'for a in place for b in ['极慢','慢','中速','快','极快']for c in ['三','一','十一','九','七','五']])
def produce(n=192):
 r=np.random.default_rng(81522306)
 g=(r.random((n,11,30)).argsort(2)<15).astype(np.int8)
 a=r.random((n,11,30)).argsort(2)
 b=r.random((n,11,30)).argsort(2)
 while (a==b).any():
  z=(a==b).any(2);b[z]=r.random((z.sum(),30)).argsort(1)
 return g,np.stack((a,b),2)
def encode(g,F,order):
 # Mapping between textual world positions and anonymous 330 lexical identifiers is fixed throughout one book.
 p=np.argsort(order)
 x=(F+np.arange(11)[None,:,None,None]*30).transpose(0,2,1,3).reshape(len(g),2,-1)
 return g.reshape(len(g),-1)[:,p],order[x[:,:,p]]
def group(s,G,T):
 g=np.random.default_rng(7077288+s)
 d=np.load(where/f'vault_{s}.npz')
 order=g.permutation(330)
 x,t=encode(G,T,order)
 gt=G[:64].copy();tt=T[:64].copy()
 gt[:,1]=gt[:,0];tt[:,1]=tt[:,0]
 gx,tx=encode(gt,tt,order)
 n=len(G);m=np.arange(n)[:,None,None]
 v=d['vectors'];angles=d['axes'];offset=d['shift']
 # New spatial positions for calibration and testing. Each batch covers all motions once, order unknown.
 k=g.random((n,2,30)).argsort(2)
 kA,kB=k[:,0],k[:,1]
 event=T[m,0,G[m,0,kA[:,:,None]],kB[:,None,:]]
 sites=g.uniform(-60,60,(n,2,30,2))@angles+offset
 h=sites-v[k]+g.normal(0,.012,sites.shape)
 last=sites+g.normal(0,.012,sites.shape)
 clips=np.stack([h,last],axis=3).astype('f')
 nextA=sites[:64,0,:,None]
 q=np.random.default_rng(8943532+s)
 outcomes=v[event[:64]]+nextA+q.normal(0,.012,event[:64].shape+(12,))
 def contaminated():
  records=[]
  for i in range(5):
   y=np.where(q.random(event[:64].shape)<.1,q.integers(30,size=event[:64].shape),event[:64])
   records.append((v[y]+nextA+q.normal(0,.012,y.shape+(12,))).astype('f'))
  return np.stack(records)
 np.savez_compressed(where/f'language_{s}.npz',words=texts()[np.argsort(order)],guard=x[:64],rule=t[:64],doubleG=gx,doubleT=tx)
 np.savez_compressed(where/f'trials_{s}.npz',clips=clips[:64],future=outcomes.astype('f'),corrupt=contaminated())
 np.savez_compressed(where/f'deploy_{s}.npz',guard=x[64:],rule=t[64:])
 np.savez_compressed(where/f'input_{s}.npz',clips=clips[64:])
 np.savez_compressed(where/f'truth_{s}.npz',actual=order[:30],kA=kA,kB=kB,answer=event,guard=G[:,0],table=T[:,0])
 print(s,x.shape,event.shape,flush=True)
if __name__=='__main__':
 A,B=produce()
 assert len(np.unique(B[:,0].reshape(-1,30),axis=0))==384
 for s in range(6200,6209):group(s,A,B)

