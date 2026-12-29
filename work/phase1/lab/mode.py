from latent import *
def twostate(x,ix):
 # Projection pursuit for a discrete switch, no actuator identification.
 mu=x.mean(0);Y=x-mu
 w,c=eigh(Y.T@Y/len(Y),subset_by_index=(Y.shape[1]-48,Y.shape[1]-1))
 c=c[:,::-1]/np.sqrt(w[::-1]+w[-1]*1.e-7)
 Z=Y@c
 rng=np.random.default_rng(431)
 D=np.c_[np.eye(48),rng.normal(size=(48,64))]
 candidates=[]
 for it in range(36):
  V=Z@D;V/=V.std(0)
  cut=np.zeros(V.shape[1])
  for j in range(5):
   a=V>=cut;cnt=a.sum(0).clip(1,len(V)-1)
   l=(V*a).sum(0)/cnt;r=(V*~a).sum(0)/(len(V)-cnt)
   cut=.5*(l+r)
  t=a.astype(float)-a.mean(0);t/=t.std(0).clip(.0001,None)
  D=Z.T@t/len(Z);score=np.linalg.norm(D,axis=0)
  D/=score.clip(1.e-6,None)
  if it%5==0 or it==35: 
   initial=a[ix[:,1]==0].mean(0)
   changed=(a[1:]!=a[:-1])[np.diff(ix[:,0])==0].sum(0)
   valid=(np.minimum(initial,1-initial)<.12)&(changed>=.2*(ix[:,0].max()+1))&(changed<=3*(ix[:,0].max()+1))
   candidates.append((np.where(valid,score,-1),D.copy(),cut.copy()))
 s,D,b=max(candidates,key=lambda x:max(x[0]))
 k=np.argmax(s)
 return mu,c@D[:,k],b[k],s[k]
if __name__=='__main__':
 for key in 'AB':
  ix,x=V(key);mu,q,b,s=twostate(x,ix);z=(x-mu)@q
  bits=z>=b
  if bits[ix[:,1]==0].mean()>.5:bits=~bits
  print(key,b,s,bits.mean(),bits[ix[:,1]==0].mean())
  print('ever',sum(bits[i].any()for i in groups(ix)), 'switch count',np.bincount([np.count_nonzero(np.diff(bits[i]))for i in groups(ix)]))
  for j in range(8):print(''.join(str(int(i))for i in bits[ix[:,0]==j]))


