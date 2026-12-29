"""Private simulator, including the scoring key. No solver or deployment code imports this file."""
from pathlib import Path
import numpy as np
from word_source import produce, encode, texts

def make(s):
    # Regenerate the exact observations with stored sensor axes (independent of QR sign conventions).
    rng = np.random.default_rng(8319746+s)
    rng.normal(size=(12,2))
    with np.load(Path(__file__).parent/'weights'/'axes.npz') as db:
        axes = db[str(s)]
    shift=rng.uniform(-3,3,12)
    th=np.arange(6)*np.pi/3
    u=np.stack([np.cos(th),np.sin(th)],1)
    v=(u[None]*np.array([.70,1.1,1.5,1.9,2.30])[:,None,None]).reshape(-1,2)@axes
    camera={}
    for tag,n in [('train',32768),('discover',4096),('feedback',8192),('held',8192)]:
        labels=rng.integers(30,size=n)
        extent=42 if tag=='held' else 15
        pos=rng.uniform(-extent,extent,(n,1,2))@axes+shift
        camera[tag]=(pos+np.arange(3)[None,:,None]*v[labels,None]+rng.normal(0,.012,(n,3,12))).astype('f')
    # Original 128 test programs, none used for training or naming.
    G,T=produce()
    rng=np.random.default_rng(7077288+s)
    order=rng.permutation(330)
    g,t=encode(G,T,order)
    n=len(G)
    k=rng.random((n,2,30)).argsort(2)
    ii=np.arange(n)[:,None,None]
    event=T[ii,0,G[ii,0,k[:,0,:,None]],k[:,1,None,:]]
    sites=rng.uniform(-60,60,(n,2,30,2))@axes+shift
    first=sites-v[k]+rng.normal(0,.012,sites.shape)
    last=sites+rng.normal(0,.012,sites.shape)
    clips=np.stack([first,last],3).astype('f')
    deploy=(g[64:],t[64:],clips[64:])
    key=(order[:30],labels,v,event[64:],texts()[np.argsort(order)])
    # The third, independent calibration set. Exactly the same seed and draws as thirty_more.py.
    z=np.random.default_rng(72810063)
    G=(z.random((64,11,30)).argsort(2)<15).astype(np.int8)
    a=z.random((64,11,30)).argsort(2)
    b=z.random((64,11,30)).argsort(2)
    while (a==b).any():
        mask=(a==b).any(2)
        b[mask]=z.random((mask.sum(),30)).argsort(1)
    T=np.stack((a,b),2)
    g,t=encode(G,T,order)
    assert len(np.unique(np.concatenate([deploy[1][:,:,order[:30]],t[:,:,order[:30]]]).reshape(-1,30),axis=0))==384
    doubleG,doubleT=G.copy(),T.copy()
    doubleG[:,10]=G[:,0]
    doubleT[:,10]=T[:,0]
    dg,dt=encode(doubleG,doubleT,order)
    nt=dt.copy()
    for j in range(64):
        f=T[j,0,0]
        swap=next((a,b)for a in range(30)for b in range(a+1,30)if f[b]!=T[j,0,1,a]and f[a]!=T[j,0,1,b])
        i,h=order[300+np.array(swap)]
        nt[j,0,i],nt[j,0,h]=nt[j,0,h],nt[j,0,i]
    rng=np.random.default_rng(s+49875131)
    k=rng.random((64,2,30)).argsort(2)
    pos=rng.uniform(-80,80,(64,2,30,2))@axes+shift
    x=(np.stack([pos-v[k],pos],3)+rng.normal(0,.012,(64,2,30,2,12))).astype('f')
    ii=np.arange(64)[:,None,None]
    y=T[ii,0,G[ii,0,k[:,0,:,None]],k[:,1,None,:]]
    _=rng.random((7,64,30,30))
    _=rng.integers(30,size=_.shape)
    future=(pos[:,0,:,None]+v[y]+rng.normal(0,.012,(1,*y.shape,12))[0]).astype('f')
    def observe(j,a,b):
        return future[j,a,b].copy()
    return camera,(g,t,dg,dt,nt,x,observe),deploy,key

