from le_score import *
def report(a,g,tag,filename):
 n=len(a);w=boot_w(n,6000)
 target=points(g['y']);end=points(g['end'])
 movement=dist(target,points(g['s'])[:,None])
 cost=dist(target[:,:,None],end[:,None])
 rows=[];detail=[]
 for j,mode in enumerate(['full','return']):
  ix=slice(3*j,3*j+3)
  errors=[np.take_along_axis(cost,sel[:,ix,None],axis=-1)[...,0]for sel in a.transpose(1,0,2)]
  default,stable=errors
  for i in range(n):
   for z in range(3):
    detail.append(dict(group=tag,goal=mode,scene=i,task=z,motion=movement[i,z],default=default[i,z],stable=stable[i,z],
     old_choice=a[i,0,ix][z],new_choice=a[i,1,ix][z]))
  for pool,valid in [('moved',movement>=5.),('all',np.ones_like(movement,bool))]:
   denom=w@valid.sum(1)
   def stats(v,name):
    z=(v*valid).sum(1)
    return interval([z.sum()/valid.sum(),*np.percentile((w@z)/denom,[2.5,97.5])],name)
   row=dict(group=tag,goal=mode,subset=pool,scenes=valid.any(1).sum(),tasks=valid.sum(),**stats(default,'original'),**stats(stable,'stable'),
    **stats(default-stable,'saved'),**stats(stable<=5,'hit5'),**stats(stable<=10,'hit10'),**stats((stable<=10).astype(int)-(default<=10),'gain10'),
    **stats((stable<default-1.e-6),'improved'),**stats((stable>default+1.e-6),'hurt'))
   rows.append(row)
   print(tag,mode,pool,valid.sum(),*(round(row[k],4)for k in ['original','stable','saved','saved_lo','saved_hi','hit10','gain10']))
 write('summary/'+filename+'.csv',rows);write('summary/'+filename+'_detail.csv',detail)
if __name__=='__main__':
 b=np.load('raw/le_choices.npz');i=b['methods'].tolist().index('both')
 a=np.stack([b['select'][:,i],np.load('raw/le_stable.npz')['choices']],1)
 pack=[dict(np.load(home/f'grade{k:03d}.npz'))for k in range(0,256,8)]
 g={k:np.concatenate([b[k]for b in pack])for k in pack[0]}
 report(a,g,'same_tasks','Le_stable')
