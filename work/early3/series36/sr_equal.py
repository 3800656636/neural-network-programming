from sr_score import *
def main():
 t=judge('contact')[:,1,:8];y=judge('y')[:,1,:8]
 tr=np.linalg.norm(center(y)-center(judge('old'))[:,None],axis=-1)
 u=np.concatenate([np.load(root/'input'/f'x{k}.npz')['a']for k in range(24,216,8)])
 size=np.linalg.norm(u[:,:,-1],axis=-1)
 sc=readpart('before',24,216)[:,0];i,j=np.triu_indices(8,1)
 W=boot_w(192,6000);rows=[]
 for k,z in enumerate([t[:,:,1:].sum(-1),-t[:,:,1:].sum(-1),tr]):
  d=z[:,i]-z[:,j];q=(sc[:,i,k]-sc[:,j,k])*d
  keep=t[:,i,0]&t[:,j,0]&(abs(d)>1e-5)&(abs(size[:,i]-size[:,j])<1e-5)
  hit=(((q>0)+.5*(q==0))*keep).sum(1)
  den=keep.sum(1);m=W@den
  row=dict(word=k,n=den.sum(),scenes=(den>0).sum(),rate=hit.sum()/den.sum(),lo=np.percentile(((W@hit)[m>0]/m[m>0]),2.5),hi=np.percentile(((W@hit)[m>0]/m[m>0]),97.5))
  rows.append(row);print(row)
 write(root/'equal.csv',rows)
if __name__=='__main__':main()
