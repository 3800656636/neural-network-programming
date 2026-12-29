"""Post hoc interpretation only. No model fitting / centroid fitting here.
Select a single count and polarity per property using only single-skill training episodes.
Blind to the 50 combination episodes until the assignments of properties are locked.
"""
import numpy as np, json
from pathlib import Path
from scipy.stats import rankdata
from tree import root, K, paths, counts
targets={
 '空间':{'ee_bowl_dist':'夹爪到碗距离','ee_drawer_dist':'夹爪到抽屉距离','bowl_drawer_dist':'碗到抽屉距离','ee_z':'夹爪高度','bowl_z':'碗高度'},
 '状态':{'grip_width':'夹爪开度','drawer_open_m':'抽屉开度','drawer_open':'抽屉打开','drawer_closed':'抽屉闭合','bowl_lifted':'碗高于初始位置 3 cm','bowl_inside':'碗在抽屉内'},
 '交互':{'ee_bowl_contact':'夹爪与碗接触','both_fingers':'双指接触碗','ee_drawer_contact':'夹爪与抽屉接触','bowl_drawer_contact':'碗与抽屉接触','bowl_held':'夹持抬起','carrying':'夹持移动','pushing':'接触且关屉','onset':'双指刚接触','release':'双指接触结束'},
 '动力学':{'bowl_speed':'碗速度','ee_vz':'夹爪升降速度','bowl_vz':'碗升降速度','ee_bowl_approach_speed':'接近碗速度','ee_drawer_approach_speed':'接近抽屉速度','drawer_closing_speed':'关屉速度','grip_closing_speed':'夹爪闭拢速度'}}
objects={'ee':'夹爪中心','bowl':'碗中心','drawer':'抽屉区域中心','bottle':'酒瓶中心'}
keys=[(group,k,name)for group,d in targets.items()for k,name in d.items()]
P=paths()
def dataset(task):
 with np.load(root/(task+'.npz'))as f, np.load('runs/truth_'+task+'.npz')as t:
  index=f['index'];assert np.array_equal(index,t['index'])
  y={k:t[k]for k in t.files}
  y['carrying']=y['bowl_held']&(y['bowl_speed']>.05)
  y['pushing']=y['ee_drawer_contact']&(y['drawer_closing_speed']>.02)
  b=y['both_fingers']
  y['onset']=(~np.roll(b,1))&b&(index[:,1]>0)
  y['release']=np.roll(b,1)&(~b)&(index[:,1]>0)
  return index,y,f['neutral'],f['leaf']
def metric(X,y,typ):
 # Return signed rank effects. Binary targets use 2*AUC-1, continuous use Spearman.
 if typ=='AUC':
  pos=y.sum()
  if pos==0 or pos==len(y):return None
  return 2*(X[y].mean(0)-(len(y)+1)/2)/(len(y)-pos)
 if np.ptp(y)<.005:return None
 v=rankdata(y);v-=v.mean()
 a=X-X.mean(0)
 return (v@a)/np.maximum(1e-8,np.linalg.norm(v)*np.linalg.norm(a,axis=0))
def spatial(leaf,y,ii,obj):
 # Compare a cell's proposition occupancy at the true and time-swapped object positions.
 r=y[obj+'_row'][ii];c=y[obj+'_col'][ii]
 # Skip displacements smaller than half a cell.
 v=np.arange(len(ii));j=np.roll(v,len(v)//2)
 ok=np.hypot(r-r[j],c-c[j])>=.5
 if ok.sum()<2:return None
 rr,cc=np.indices((12,12)).reshape(2,-1)+.5
 W=np.exp(-((r[:,None]-rr)**2+(c[:,None]-cc)**2)/(2*.8**2))
 W/=W.sum(1,keepdims=True)
 # Soft proximity summed over all five rounds. Both readings use the same time slice.
 h=leaf[ii];a=np.zeros((len(ii),K[-1]));z=np.zeros_like(a)
 for o,w in [(a,W),(z,W[j])]:
  np.add.at(o,(v[:,None,None],h),w[:,None,:])
 def tiers(o):return np.concatenate([o.reshape(len(ii),k,-1).sum(-1)for k in K],1)
 d=tiers(a)[ok]-tiers(z)[ok]
 # Prevent tiny Gaussian tails voting on distant positions.
 return np.where(abs(d)<.01,0,np.sign(d)).mean(0)
def episode_results(task):
 idx,y,u,h=dataset(task)
 A,B=counts(u),counts(h);n=len(keys)+len(objects)
 metrics=np.full((50,2,n,len(P)),np.nan)
 for i in range(50):
  ii=np.where(idx[:,0]==i)[0]
  for q,(x,leaf)in enumerate([(A,u),(B,h)]):
   R=rankdata(x[ii],axis=0)
   for j,(group,k,name)in enumerate(keys):
    s=metric(R,y[k][ii],'AUC'if y[k].dtype==bool else 'rho')
    if s is not None:metrics[i,q,j]=s
   for j,k in enumerate(objects):
    s=spatial(leaf,y,ii,k)
    if s is not None:metrics[i,q,len(keys)+j]=s
 return metrics
def avg(x):
 return np.nansum(x,axis=0)/np.maximum(1,np.isfinite(x).sum(0))
def factor(kind):
 return (.5,.5)if kind in ('AUC','local')else (1.,0.)
def measure(raw,kind,sign):
 a,b=factor(kind)
 v=raw[np.isfinite(raw)]*sign*a+b
 if len(v)<1:return dict(n=0,mean=None)
 rng=np.random.default_rng(581)
 ci=np.quantile(v[rng.integers(len(v),size=(2000,len(v)))].mean(1),[.025,.975])
 return dict(n=len(v),mean=round(float(v.mean()),4),ci=np.round(ci,4).tolist())
def spec():
 y=dataset('bowl')[1]
 return [(g,k,name,'AUC'if y[k].dtype==bool else 'rho')for g,k,name in keys]+[('物体',k,name,'local')for k,name in objects.items()]

def nominate():
 notes=spec()
 singles=np.concatenate([episode_results(t)for t in ['bowl','close']])
 train=singles[np.tile(np.arange(50)<40,2)]
 test=singles[np.tile(np.arange(50)>=45,2)]
 np.savez_compressed(root/'audit_single.npz',data=singles)
 S=avg(train[:,0])
 ends=np.cumsum([0]+K)
 out=[]
 for j,(g,k,name,kind) in enumerate(notes):
  n=int(np.isfinite(train[:,0,j,0]).sum())
  if n<5:
   out.append(dict(group=g,k=k,name=name,kind=kind,n=n))
   continue
  picks=[int(start+np.argmax(np.abs(S[j,start:end])))for start,end in zip(ends,ends[1:])]
  top=int(np.argmax(np.abs(S[j])));sg=1 if S[j,top]>=0 else -1
  out.append(dict(group=g,k=k,name=name,kind=kind,n=n,path=P[top],col=top,sign=sg,train=measure(train[:,0,j,top],kind,sg),simple=measure(test[:,0,j,top],kind,sg),levels=[dict(path=P[p],col=p,sign=1 if S[j,p]>=0 else -1)for p in picks]))
 (root/'nominated.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf8')
 print('locked',len(out),flush=True)
def audit():
 out=json.loads((root/'nominated.json').read_text(encoding='utf8'))
 T=episode_results('combo')
 np.savez_compressed(root/'audit_combo.npz',data=T)
 idx,y,u,h=dataset('combo');x=counts(u)
 # Compare states at the same relative stage across the 50 different episodes.
 # Normalize progress within episode and use 20 bins; no progress variable used for predictions.
 phase=np.floor((idx[:,1]+.5)*20/np.bincount(idx[:,0])[idx[:,0]]).astype(int)
 for j,r in enumerate(out):
  if 'col'not in r:print('insufficient',r['k'],r['n']);continue
  p,sg,kind=r['col'],r['sign'],r['kind']
  r['combo']=measure(T[:,0,j,p],kind,sg)
  r['actual']=measure(T[:,1,j,p],kind,sg)
  for q in r['levels']:q['combo']=measure(T[:,0,j,q['col']],kind,q['sign'])
  vals=[];w=[]
  if kind!='local':
   for i in range(20):
    ii=np.where(phase==i)[0];a=y[r['k']][ii]
    m=metric(rankdata(x[ii,p],axis=0)[:,None],a,kind)
    if m is not None:
     vals.append(m[0]);w.append(int(a.sum()*(len(a)-a.sum()))if kind=='AUC'else len(a))
  if vals:
   a,b=factor(kind)
   r['matched']=round(float(np.average(vals,weights=w)*sg*a+b),4)
  print(r['k'],r['path'],sg,r['train']['mean'],r['simple']['mean'],r['combo']['mean'],r.get('matched'),r['actual']['mean'],flush=True)
 (root/'profiles.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf8')
if __name__=='__main__':nominate();audit()
