from latent import *
def silhouette(X,Y):
 d=cdist(X,X);s=[]
 for k in range(len(X)):
  y=Y[k];a=sum(d[k,Y==y])/max(1,(Y==y).sum()-1);b=min(d[k,Y==t].mean()for t in np.unique(Y)if t!=y)
  s.append((b-a)/max(a,b))
 return np.mean(s)
def best(X,k):
 return min([kmeans2(X,k,minit='++',seed=905+i,iter=30) for i in range(10)],key=lambda r:np.square(X-r[0][r[1]]).sum())
for key in 'AB':
 ix,x=V(key);mu,Q,v=basis(x,ix);Z=(x-mu)@Q
 a=np.stack([Z[i].mean(0)for i in groups(ix)])
 for d in [2,3,4,6]:
  Y=a[:,:d]
  for n in [2,3,4]:
   c,l=best(Y,n)
   print(key,d,n,np.round(silhouette(Y,l),2),np.bincount(l))
  if d==3:
   c,l=best(Y,2);print(c.round(3));print(l)
   for t in [0,1]:
    print('group',t)
    ids=np.where(l==t)[0][:3]
    for idx in ids:
     z=Z[ix[:,0]==idx,:3]
     print(idx,z[::5].T.round(2))

