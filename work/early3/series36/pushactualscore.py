from stats36 import *
def eval_select():
 r=np.random.default_rng(49404231)
 a=np.load('raw/H_dry_1.npz');b=np.load('raw/H_dry_3.npz')
 N=a['e_input'].shape[0]
 indices=np.argsort(r.random((500,N)),axis=1)
 boot=boot_w(1024,2000)
 rows=[]
 for method in ['input','donor']:
  key='e_'+method;z=a[key];v=b[key]
  best=np.mean(v,0).argmin(1)
  assert z.shape==(256,4,4) and v.shape==(1024,4,4)
  for M in [0,1,2,4,8,16,32,64,128,256]:
   chosen=z[indices[:,:M]].sum(1).argmin(2)
   for rotation in range(4):
    p=np.bincount(chosen[:,rotation],minlength=4)/len(chosen)
    avg=v[:,rotation]@p
    original=v[:,rotation,0]
    ref=v[:,rotation,rotation]
    dt=original-avg
    row=dict(method=method,observations=M,angle=rotation*90,chosen=p[rotation],empiricalOpt=p[best[rotation]],nchoices=M*4,mse=avg.mean(),noEdit=original.mean(),known=ref.mean(),gain=dt.mean(),sdDraw=v[:,rotation].mean(0)[chosen[:,rotation]].std(),p0=p[0],p1=p[1],p2=p[2],p3=p[3])
    # This uncertainty describes generalization to test scenes conditional on the average policy, not the size of the demonstration pool.
    low,high=np.percentile(boot@dt/len(avg),[2.5,97.5])
    row.update(low=low,high=high);rows.append(row)
 write('summary/H_push_select.csv',rows)
 print('selection',[(r['method'],r['observations'],round(float(r['chosen']),4),round(float(r['mse']),5))for r in rows if r['angle']==90 and r['observations']<=16])
def eval_actual():
 d=np.load('raw/H_push_actual.npz')
 out=[];pairs=[]
 bank={k:x.astype(float)for k,x in d.items()}
 for code in ['archive']+[f'{k}_{n}'for k in ('warm','cold','out')for n in [16,64,256]]:
  bank[code+'_avg']=np.mean([bank[code+'_'+str(i)]for i in range(8460,8463)],axis=0)
 w=boot_w(1024,2400)
 for r in range(4):
  for k,mat in bank.items():
   y=mat[:,r]
   x=np.stack([y,bank['base'][:,r]-y,bank['remapped'][:,r]-y,bank['z'][:,r]-y],1)
   z=bootmat(x,w)
   row=dict(angle=90*r,key=k,n=len(x),win=(x[:,1]>0).mean())
   for h,tag in enumerate(['mse','gain','overRemap','overHold']):row.update(interval(z[:,h],tag))
   out.append(row)
  for n in [16,64,256]:
   a,b,c=[f'{p}_{n}_avg'for p in ('warm','cold','out')]
   for x,y in [(a,b),(a,c),(b,c),(a,'archive_avg'),(a,'scalar_remapped_'+str(n)),(a,'remapped'),(c,'remapped')]:
    gap=bank[y][:,r]-bank[x][:,r]
    pairs.append(dict(angle=90*r,budget=n,A=x,B=y,**interval(bootmat(gap[:,None],w)[:,0],'gain')))
 write('summary/H_push_actual.csv',out);write('summary/H_push_actual_pairs.csv',pairs)
 print('real',[(r['key'],round(float(r['mse']),5))for r in out if r['angle']==90 and (r['key'].endswith('avg') or r['key'] in ['base','z','remapped','scalar_remapped_256'])])
if __name__=='__main__':
 eval_select()
 if Path('raw/H_push_actual.npz').exists():eval_actual()
