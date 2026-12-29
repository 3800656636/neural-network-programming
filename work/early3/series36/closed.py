from synth import *
def bank(T):
 # Incremental functional composition burns no labels. Keep one representative per endpoint map.
 states=np.arange(96,dtype='uint8')
 q={states.tobytes():b''};start=q.copy()
 sizes=[]
 for length in range(1,6):
  prev=list(start.values());a=np.frombuffer(b''.join(start.keys()),'uint8').reshape(-1,96)
  start={}
  for t in range(16):
   for j,y in enumerate(T[t,a]):
    k=y.tobytes()
    if k not in q:q[k]=start[k]=prev[j]+bytes([t])
  sizes.append(len(q))
 c=np.full((len(q),5),255,dtype='uint8')
 for i,cd in enumerate(q.values()):c[i,:len(cd)]=np.frombuffer(cd,'uint8')
 return np.frombuffer(b''.join(q.keys()),'uint8').reshape(-1,96),c,sizes
def main():
 z=np.load('data/frozen_library.npz')
 T=z['machines'][0];Z=z['simulator']
 a,c,s=bank(T)
 print('coverage',s,flush=True)
 r=np.random.default_rng(902908)
 n=384;states=np.arange(96,dtype='uint8')
 hard={v.tobytes()for v in a}
 c6=[];b6=[]
 for cd in r.integers(0,16,size=(10000,6),dtype='uint8'):
  v=execute(Z,cd,states)
  if v.tobytes() not in hard:
   hard.add(v.tobytes());c6.append(cd);b6.append(v)
  if len(c6)==n:break
 assert len(c6)==n
 target4=a[r.choice(np.arange(s[2],s[3]),n,False)]
 target5=a[r.choice(np.arange(s[3],s[4]),n,False)]
 x=r.random((n,96)).argsort(1)[:,:8]
 transposed=a.T.copy();audit={};rows=[]
 for split,truth in [('four',target4),('error',target4),('five',target5),('out',np.array(b6))]:
  y=np.take_along_axis(truth,x,axis=1)
  if split=='error':
   y=y.copy();j=r.integers(8,size=n);y[np.arange(n),j]=(y[np.arange(n),j]+r.integers(1,96,size=n))%96
  for mode,lim,allow in [('strict4',s[3],0),('tolerant4',s[3],1),('tolerant5',s[4],1)]:
   hist=np.zeros((n,9,4));chosen=np.full((n,9,5),255,dtype='uint8');ask=np.full((n,8),255,dtype='uint8')
   for i in range(n):
    # Only demonstrations may have an error. All new observations are assumed reliable.
    errors=np.zeros(lim,dtype='uint8')
    for xi,yi in zip(x[i],y[i]):errors+=transposed[xi,:lim]!=yi
    keep=np.where(errors<=allow)[0]
    for j in range(9):
     if len(keep)==0:continue
     ix=keep[np.argmin(errors[keep])]
     chosen[i,j]=c[ix]
     hist[i,j]=[len(keep),np.all(a[ix]==truth[i]),np.mean(a[ix]==truth[i]),errors[ix]]
     if j==8 or len(keep)==1:continue
     pos=np.bincount((a[keep]+np.arange(96)*96).ravel(),minlength=96**2).reshape(96,96)
     q=(pos**2).sum(1).argmin()
     ask[i,j]=q;keep=keep[transposed[q,keep]==truth[i,q]]
   for j in [0,1,2,4,6,8]:
    k,full,frac,e=hist[:,j].T
    rows.append(dict(group=split,search=mode,candidates=lim,n=n,budget=j,asked=(ask[:,:j]!=255).sum(1).mean(),full=full.mean(),mean=frac.mean(),none=np.mean(k==0),unique=np.mean(k==1),falseUnique=np.mean((k==1)&(full==0))))
   akey=split+'_'+mode
   audit[akey+'_codes']=chosen;audit[akey+'_ask']=ask;audit[akey+'_stat']=hist;audit[split+'_answer']=truth
   print(split,mode,np.round([v['full']for v in rows[-6:]],3),rows[-1]['falseUnique'],flush=True)
 np.savez_compressed('raw/F3_tolerant.npz',x=x,**audit)
 dump('summary/F3_tolerant.csv',rows)
if __name__=='__main__':main()
