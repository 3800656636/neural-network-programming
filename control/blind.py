"""Learning, hypothesis testing and compilation. Inputs exclude the scoring key."""
from support import *
from thirty_closed import closed

def components(y,r):
    # Radius graph. Only materialize 128 of its rows per batch. Label by first occurrence.
    y=y.astype('d')
    d2=(y*y).sum(1)
    nbr=[]
    for j in range(0,len(y),128):
        sub=y[j:j+128]
        within=d2[j:j+128,None]+d2[None]-2*sub@y.T <= r*r
        nbr.extend([np.flatnonzero(t)for t in within])
    labels=np.full(len(y),-1)
    i=0
    for a in range(len(y)):
        if labels[a]>=0:continue
        labels[a]=i
        stack=[a]
        while stack:
            u=nbr[stack.pop()]
            new=u[labels[u]<0]
            labels[new]=i
            stack.extend(new)
        i+=1
    return labels,np.flatnonzero(np.bincount(labels)>=max(8,len(y)//512))

def discover(data,d):
    a=data['discover']
    p=sensor(a,d)
    effect=execute(p,d)
    radius=2.5*np.median(np.linalg.norm(a[:,2]-a[:,1]-effect,axis=1))
    labels,K=components(effect,radius)
    key=np.stack([p[labels==j].mean(0).flatten()for j in K])
    Q=unit(key)
    gap=1-(Q@Q.T-np.eye(len(Q))).max()
    target=[];sel=[]
    for stage in ('discover','feedback','train'):
        for x in np.array_split(data[stage],8):
            words=sensor(x,d).reshape(-1,72)
            sel.append((unit(words)@Q.T).argmax(1))
            target.append((x[:,2]-x[:,0])/2)
    target,sel=map(np.concatenate,(target,sel))
    means=np.stack([target[sel==j].mean(0)for j in range(len(Q))])
    result=calibrate(key,means,d)
    scale=np.float32(np.log((len(Q)-1)*1000)/gap)
    return dict(key=Q,write=result,scale=scale,raw=means)

def acquire(G,T,n,read,fixed=None):
    history=[]
    seen=np.zeros((n,n),bool)
    def ask(a,b):
        assert not seen[a,b]
        seen[a,b]=True
        history.append((int(a),int(b),int(read(a,b))))
    for i,j in (fixed if fixed is not None else ((k,k)for k in range(n))):
        ask(i,j)
    while True:
        number,w=closed(n,history,G,T)
        if number==1:
            return history,number,w[0]
        if number!=2 or fixed is not None or len(history)>=40:break
        pair=separate(G,T,*w,seen)
        if pair is None:break
        ask(*pair)
    return history,number,None

def learn(s,d,bank,calibration,panels):
    G,T,twinG,twinT,nearT,x,observe=calibration
    n=len(bank['key'])
    if n!=x.shape[2]:raise ValueError('Missing or extra anonymous groups')
    ids=(unit(sensor(x.reshape(-1,2,12),d).reshape(-1,72))@bank['key'].T).argmax(1).reshape(len(G),2,n)
    if not (np.sort(ids,axis=2)==np.arange(n)).all():raise ValueError('Incomplete probe pool')
    pos=ids.argsort(2)
    effect=execute(bank['write'],d)
    rng=np.random.default_rng(s+78128681)
    trace=[]
    for j in range(panels):
        # Only the requested future is exposed. Each method spends its own budget.
        def read(a,b):
            left,right=pos[j,0,a],pos[j,1,b]
            z=observe(j,left,right)-x[j,0,left,1]
            return np.argmin(((effect-z)**2).sum(1))
        idx=rng.permutation(n*n)
        random=[(u//n,u%n)for u in idx]
        diag=[(k,k)for k in range(n)]+[((k+1)%n,k)for k in dict.fromkeys(idx%n)]
        for mode,g,t,pairs in [('clean',G,T,None),('random40',G,T,random[:40]),
                                ('diag40',G,T,diag[:40]),('random88',G,T,random[:88]),
                                ('copy',twinG,twinT,None),('near',twinG,nearT,None)]:
            log,k,c=acquire(g[j],t[j],n,read,pairs)
            trace.append(dict(panel=j,mode=mode,steps=len(log),found=k,
                              code=None if c is None else c.tolist(),history=log))
    return trace

def compile_program(s,bank,name,g,t):
    # Map only the represented subset into a memory. No labels or answer vectors at runtime.
    L,n=len(g),len(name)
    back=np.full(t.shape[-1],-1)
    back[name]=np.arange(n)
    targets=back[t[:,:,name]]
    if targets.min()<0:raise ValueError('An output has no target in the bank')
    c=g[:,name].astype('f')
    rng=np.random.default_rng(s+1916273)
    f=rng.random((L,n)).argsort(1)
    r=rng.random((L,2*n)).argsort(1)
    order=np.arange(L)[:,None]
    k=bank['key']
    one=k[f]
    flag=(2*c[order,f]-1)[:,:,None]
    two=np.concatenate([np.tile(k,(2,1)),np.repeat([-1.,1.],n).astype('f')[:,None]],1)[r]
    dest=targets.reshape(L,2*n)[order,r]
    payload=bank['write'][dest]
    return {'scale':bank['scale'], 'M0_0':one,'M0_1':flag,'M0_2':two,'M0_3':payload}

