"""Score sealed LeWM decisions in the physical evaluator, by T landmarks, with scene-wise CIs."""
from stats36 import *
home=Path('data/lewm')
def points(y):
 theta=y[...,4]
 s,c=np.sin(theta),np.cos(theta)
 q=np.stack([np.stack([c,s],-1),np.stack([-s,c],-1)],-2)
 return np.array([[-45.,15.],[45.,15.],[0.,105.]])@q+y[...,None,2:4]
def dist(x,y):return np.sqrt(((x-y)**2).sum(-1).mean(-1))
def grade():
 a=np.load('raw/le_choices.npz')
 choices=a['select'];methods=a['methods'].tolist()
 pack=[dict(np.load(home/f'grade{k:03d}.npz'))for k in range(0,256,8)]
 g={k:np.concatenate([b[k]for b in pack])for k in pack[0]}
 n=len(choices)
 target=points(g['y']);start=points(g['s']);end=points(g['end'])
 movement=dist(target,start[:,None])
 cost=dist(target[:,:,None],end[:,None])
 assert choices.shape==(n,len(methods),6)
 meta=[];diff=[];detail=[];sums=[];w=boot_w(n,6000)
 for j,mode in enumerate(['full','return']):
  err={key:np.take_along_axis(cost,choices[:,m,j*3:j*3+3,None],axis=-1)[...,0]for m,key in enumerate(methods)}
  err.update(still=movement,oracle=cost.min(-1),uniform=cost.mean(-1))
  assert np.all(err['both']>=err['oracle']-1e-9)
  for i in range(n):
   for l in range(3):
    row=dict(goal=mode,scene=i,seed=g['seed'][i],task=l,T_motion=movement[i,l],main=int(movement[i,l]>=5.))
    row.update({key:err[key][i,l]for key in err})
    row.update({key+'_choice':choices[i,m,3*j+l]for m,key in enumerate(methods)})
    detail.append(row)
  for pool,valid in [('moved',movement>=5.),('all',np.ones_like(movement,bool))]:
   denom=w@valid.sum(1)
   assert denom.min()>0
   def stats(v,name):
    z=(v*valid).sum(1)
    return interval([z.sum()/valid.sum(),*np.percentile((w@z)/denom,[2.5,97.5])],name)
   common=dict(goal=mode,subset=pool,tasks=int(valid.sum()),scenes=int(valid.any(1).sum()))
   for key,v in err.items():
    r=dict(**common,method=key,**stats(v,'rmse'),**stats(v<=5.,'within5'),**stats(v<=10.,'within10'),median=np.median(v[valid]))
    if key=='uniform':
     for f in ['within5','within10']:
      r.update(stats((cost<=int(f[6:])).mean(-1),f))
     r['median']=''
    sums.append(r)
    if pool=='moved':print(mode,key,valid.sum(),round(r['rmse'],3),round(r['within5'],3),round(r['within10'],3))
   for key in ['base','angle','speed','scalar','input','wrong','still','uniform']:
    v=err[key];mx=err['both']
    delta=v-mx
    d=dict(**common,reference=key,method='both',**stats(delta,'saved'),
           **stats((mx<=5.).astype(int)-(v<=5.),'hit5_gain'),
           **stats((mx<=10.).astype(int)-(v<=10.),'hit10_gain'),
           relative=float(delta[valid].sum()/v[valid].sum()),wins=(delta[valid]>1e-6).mean(),ties=(abs(delta[valid])<=1e-6).mean())
    if key=='uniform':
     for f,width in [('hit5_gain',5),('hit10_gain',10)]:d.update(stats((mx<=width)-(cost<=width).mean(-1),f))
    diff.append(d)
   comp=err['angle']+err['speed']-err['base']-err['both']
   meta.append(dict(**common,**stats(comp,'gain_over_addition')))
 write('summary/Le_physical.csv',sums);write('summary/Le_differences.csv',diff)
 write('summary/Le_interaction.csv',meta);write('summary/Le_goals.csv',detail)
if __name__=='__main__':grade()
