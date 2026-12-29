from lx_grade import *
def main():
 f=np.load(o/'direct.npz');g=load_all()[3];rows=[]
 e=f['err'].astype(float);z=f['near'];r=np.arange(256)
 for i,name in enumerate(names[:21]):
  x=e[:,i];j=z[:,i];y=g[r[:,None],j,i]*1.
  row=dict(name=name)
  for key,v in [('gain',x[:,0]-x[:,1]),('swap',x[:,2]-x[:,1]),('slot',x[:,3]-x[:,1]),('mean',x[:,4]-x[:,1]),
                ('raw',y[:,0]),('cmd',y[:,1]),('incr',y[:,1]-y[:,0]),('wrong',y[:,1]-y[:,2]),('specific',y[:,1]-y[:,4])]:
   row.update(interval(ci(v),key))
  rows.append(row)
  print(name,*[round(row[k],3)for k in ['gain','swap','mean','raw','cmd','incr_lo','wrong_lo','specific_lo']])
 write(o/'direct.csv',rows)
 rr=[]
 for group,idx in [('all',slice(21)),('original',slice(7)),('extra',slice(7,16)),('direction',slice(16,21))]:
  a=e[:,idx].mean(1);row=dict(group=group)
  for k,v in [('base',a[:,0]),('gain',a[:,0]-a[:,1]),('swap',a[:,2]-a[:,1]),('slot',a[:,3]-a[:,1]),('mean',a[:,4]-a[:,1])]:row.update(interval(ci(v),k))
  rr.append(row)
 write(o/'overall.csv',rr)
if __name__=='__main__':main()

