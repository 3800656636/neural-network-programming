import numpy as np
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
