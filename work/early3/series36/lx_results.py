from lx_grade import *
def prepare():
 ks=range(640,896,8)
 np.savez(o/'actions.npz',a=np.concatenate([np.load(o/'in'/f'x{k}.npz')['a']for k in ks]))
 np.savez(o/'white.npz',cost=np.concatenate([((f['pred'][0,:,0].reshape(8,16,1536)-f['y'][0])**2).mean(-1)for f in [np.load(o/'cache'/f'v{k}.npz')for k in ks]]))
 from sr_score import judge as old_judge
 y=old_judge('y')[:,1];ro=np.load('semredo/sealed.npz')['actions']
 np.savez(o/'legacy.npz',y=y,old=old_judge('old'),seed=old_judge('seed'),white=ro[:,0,1,0],base=ro[:,1,1,0],brief=ro[:,1,1,2])
def compare():
 rows=[];comparisons=[];audit=[]
 for old in [1,0]:
  f=np.load(o/f'duel{old}.npz');keys=f['keys'].tolist()
  acts=dict(zip(keys,f['cost'][0 if old else 128:].argmin(-1).T))
  if old:
   g=np.load(o/'legacy.npz');p=points(g['y']);err=dist(p[:,:8],p[:,8:]);ids=g['seed']
   assert np.array_equal(acts['base'],g['base'])
   acts.update(white=g['white'],brief=g['brief'])
  else:
   ids,err=load_all()[:2];acts['white']=np.load(o/'white.npz')['cost'].argmin(1)
   r=np.concatenate([np.load(o/'trace'/f'field{k}.npz')['cost'] for k in range(640,896,8)])
   print('compare',[(name,(acts[name]!=r[:,j].argmin(1)).sum())for name,j in [('base',0),('env4',3),('env0',8)]])
  n=len(ids);w=boot_w(n,6000).astype(float)/n
  def interval_(x,k):
   return interval([x.mean(),*np.percentile(w@x,[2.5,97.5])],k)
  cost={name:err[np.arange(n),j]for name,j in acts.items()}
  hits={name:(e<=5)*1. for name,e in cost.items()}
  for name,e in cost.items():
   r=dict(scenes=n,method=name,hits=int(hits[name].sum()),**interval_(e,'error'),**interval_(hits[name]*100,'rate'))
   rows.append(r)
   if name[-1].isnumeric() and name[-3:-1]=='50':continue
   five=[]
   for b in ['base','none','old7','dir5','shift','swap','zero','slot','env0']:
    d=100*(hits[name]-hits[b]);v=interval_(d,'pp')
    comparisons.append(dict(scenes=n,method=name,ref=b,wins=(d>0).sum(),losses=(d<0).sum(),**v,**interval_(cost[b]-e,'reduction')))
    if b=='base':five=[round(val,1)for val in v.values()]
   print(n,name,r['hits'],round(r['rate'],2),round(r['error'],3),five)
  for i in range(n):audit.append(dict(scenes=n,seed=ids[i],**{name:int(v[i]) for name,v in acts.items()},**{'err_'+name:v[i] for name,v in cost.items()}))
 write(o/'duels.csv',rows);write(o/'delta.csv',comparisons);write(o/'scene_detail.csv',audit)
if __name__=='__main__':
 if 'prep' in sys.argv:prepare()
 else:compare()


