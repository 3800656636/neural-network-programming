from core import *
def sym(m,w,D,preserve=True):
 M=(m.left.double()@m.right.double())
 # Column coordinates U span what each old turn reads; rows of V span what it changes.
 U=[];V=[];J=[]
 for i in [1,5]:
  L,S,R=torch.linalg.svd((M[i]-M[i+1])*.5,full_matrices=False)
  u=L[:,:2];v=S[:2,None]*R[:2];T=v@u
  T=T-T.trace()*.5*torch.eye(2,device=dev)
  T=T/torch.linalg.det(T).sqrt()
  U.append(u);V.append(v);J.append(T)
 U=torch.cat(U,1);V=torch.cat(V,0)
 if preserve:V=V-(V@w[0].double())@D.double()
 V=torch.linalg.solve(V@U,V)
 bank=torch.zeros((9,48,48),device=dev,dtype=torch.double)
 for k,i in enumerate([1,5]):
  for sign in [1,-1]:
   bank[i+int(sign<0)]=U[:,2*k:2*k+2]@(sign*J[k]-torch.eye(2,device=dev))@V[2*k:2*k+2]
 return bank.float()
