from stats36 import *
o=Path('lex2')
bank=np.load('../program25/PushT_hybrid_25.npz')
def data(k):return np.load(o/'cache'/f'v{k}.npz')
def parent(f,s):
 p=f['parent'][s,:,:5].astype('i');l=f['local'][s,:,:5].astype('i')
 return np.where(l>=0,l+128,p)
def km(x,n,r):
 from scipy.cluster.vq import kmeans2
 if n==1:return x.mean(0,keepdims=True)
 c,z=kmeans2(x,n,iter=13,minit='++',seed=r)
 keep=np.bincount(z,minlength=n)>=max(24,len(x)*.025)
 return c[keep]
def index(v,p,m):
 from scipy.cluster.vq import vq
 order=np.argsort(p.ravel());u=p.ravel()[order];flat=v.reshape(-1,120)
 y=np.full(len(order),-1,'i')
 for h in np.unique(u):
  ids=np.where(m['root']==h)[0]
  if len(ids)==0:continue
  ii=order[np.searchsorted(u,h):np.searchsorted(u,h+1)]
  y[ii]=ids[0]if len(ids)==1 else ids[vq(flat[ii].astype('f'),m['centers'][ids])[0]]
 return y.reshape(p.shape)
def domain(s):
 r=np.random.RandomState(834+int(s));parts=[[]for j in range(192)]
 des=range(0,256,8)if s==0 else range(256,512,8)
 # fit only to native contents from the discovery split
 for k in des:
  f=data(k);v=f['v'][s].reshape(-1,120);p=parent(f,s).ravel()
  order=np.argsort(p);u=p[order]
  for h in np.unique(p):
   ii=order[np.searchsorted(u,h):np.searchsorted(u,h+1)]
   if len(ii)>240:ii=r.choice(ii,240,False)
   parts[h].append(v[ii])
 roots=[];centers=[];counts=[]
 for h,x in enumerate(parts):
  if not x:continue
  a=np.concatenate(x).astype('f')
  if len(a)<24:continue
  n=min(5 if h>=128 else (12 if s else 3),max(1,len(a)//110))
  c=km(a,n,r);roots.extend([h]*len(c));centers.extend(c);counts.append((h,len(a),len(c)))
 m=dict(root=np.array(roots),centers=np.stack(centers).astype('f'))
 print(s,len(roots),len(set(roots)),sum(h>=128 for h in roots),sum(h>=128 for h in set(roots)),flush=True)
 np.savez(o/f'tree{s}.npz',**m)
 write(o/f'clusters{s}.csv',[dict(root=h,n_sampled=n,children=c)for h,n,c in counts])
 for k in list(des)+list(range(512,896,8)):
  d=o/'cache'/f'v{k}.npz'
  if not d.exists():continue
  f=data(k);v=f['v'][s];ix=index(v,parent(f,s),m)
  np.save(o/'anonym'/f'i{s}_{k}.npy',ix.astype('int16'))
if __name__=='__main__':
 for s in (0,1):domain(s)
