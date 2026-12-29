from stats36 import *
def scenes(j):
 items=sorted(Path('data/push').glob(f'{j}_????.npz'))
 data={name:np.concatenate([np.load(f)[name]for f in items])for name in ['coords','old','hit','seed','pastHit']}
 return data
def events(d,t=3):
 x=d['coords'][:,:,t-1]-d['old'][:,None]
 m=np.linalg.norm(x[:,:,2:4],axis=-1)
 r=np.abs((np.degrees(x[:,:,4])+180)%360-180)
 hit=d['hit'][:,:,:t].any(-1)
 y=np.stack([hit,m>15,m>2,r>2],-1)
 def pair(a,b):return a[:,:,None]&b[:,None,:]
 def gap(a):return a[:,:,None]-a[:,None,:]
 both=pair(hit,hit)
 masks=[pair(v,~v)for v in [hit,m>15,m>2,r>2]]
 masks.extend([both&(abs(gap(r))<=1)&(gap(m)>=5),both&(abs(gap(m))<=2)&(gap(r)>=3),both&pair((m>10)&(r<3),(m<=10)&(r>=3))])
 return y,masks
def ridge(x,z,y):
 # Standardization and regularization fixed before test. Only development responses enter the fit.
 x=x.astype(float);z=z.astype(float)
 std=x.std(0);sel=std>1e-6
 x=x[:,sel];z=z[:,sel];std=std[sel]
 m=x.mean(0);x=(x-m)/std;z=(z-m)/std;t=y.reshape(-1,4);t=t-t.mean(0)
 reg=len(x)*.1
 if x.shape[1]>len(x):
  f=x.T@np.linalg.solve(x@x.T+reg*np.eye(len(x)),t)
 else:f=np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@t)
 return z@f
def readout():
 D=scenes(1);E=scenes(0)
 assert len(np.intersect1d(D['seed'],E['seed']))==0
 yt,_=events(D)
 y,masks=events(E)
 X=np.load('raw/H_push_read_1.npz');Z=np.load('raw/H_push_read_0.npz')
 pred={}
 for mode in ['guided','blind']:
  for route in ['O','P','S','SP']:
   d=np.load(f'../arena29/{mode}_{route}.npz')
   for stat in ['post','prob']:
    x=Z[mode if 'S'in route else 'orig'].astype(float)
    pred[mode,route,stat]=x@d[stat][:4].T
 for k in X.files:
  pred['labelled',k,'ridge']=ridge(X[k],Z[k],yt)
 pred['unsigned','motion','none']=Z['motion'].repeat(4,1)
 keys=list(pred)
 w=boot_w(len(y),2000)
 val=np.stack(list(pred.values()),1).reshape(len(y),4,len(pred),4)
 tags=['contact','push','move','turn','condMove','condTurn','moveVsTurn','basic','conditional']
 out=[];detail=[];p=[];b=[]
 for c,mask in enumerate(masks):
  i,j,k=np.where(mask);n=mask.sum((1,2))
  delta=val[i,j]-val[i,k]
  s=np.zeros((len(y),len(pred),4));np.add.at(s,i,(delta>1e-8)+.5*(abs(delta)<=1e-8))
  ok=n>0;avg=s[ok]/n[ok,None,None]
  assert len(avg)
  for key,m in zip(keys,avg.mean(0)):detail.append(dict(mode=key[0],source=key[1],stage=key[2],event=tags[c],N=len(avg),**dict(zip(tags[:4],m))))
  t=[0,1,2,3,2,3,2][c];a=avg[:,:,t];o=(avg.sum(-1)-a)/3 if c<4 else avg[:,:,5-t]
  weights=w[:,ok];weights=weights/weights.sum(1,keepdims=True)
  data=np.stack([a,o,a-o],2)
  p.append(data.mean(0));b.append((weights@data.reshape(len(avg),-1)).reshape(len(w),-1,3))
 for sl in [slice(4),slice(4,6)]:
  p.append(np.mean(p[sl],0));b.append(np.mean(b[sl],0))
 for c,(u,v)in enumerate(zip(p,b)):
  for i,key in enumerate(keys):
   point=u[i];boots=v[:,i]
   row=dict(mode=key[0],source=key[1],stage=key[2],event=tags[c],N=int(masks[c].any((1,2)).sum()) if c<7 else '',pairs=int(masks[c].sum()) if c<7 else '')
   for k,z in enumerate(['auc','swapped','difference']):
    row.update(interval((point[k],*np.percentile(boots[:,k],[2.5,97.5])),z))
   if key[0] in ['guided','blind']:
    h=keys.index((key[0],'O','post'));pre=keys.index((key[0],key[1],'prob'))
    for ref,z in [(h,'vsO'),(pre,'vsProb')]:
     row.update(interval((point[0]-u[ref,0],*np.percentile(boots[:,0]-v[:,ref,0],[2.5,97.5])),z))
   out.append(row)
 write('summary/H_push_read.csv',out);write('summary/H_push_cross.csv',detail)
 print('read',[(r['mode'],r['source'],r['event'],round(r['auc'],3),round(r['difference'],3))for r in out if r['event']in ('conditional','basic') and r['stage']!='prob'],flush=True)
def gather(j):
 h=np.load(f'raw/H_push_write_{j}.npz')
 arr={k:v[:,:,0].astype(float)for k,v in h.items()}
 eff={k:v[:,:,1:]for k,v in h.items()}
 if j==2:
  d=np.load('raw/H_push_response_2.npz')
  arr.update(dict(d))
  del d
 for r in [1,2]:
  for k in ['content','withAction']:
   arr[f'r{r}_{k}_avg']=np.mean([arr[f'r{r}_{k}_{i}']for i in range(3)],axis=0)
  if j==2:
   for k in ['both','content','act']:
    for obj in ['response','content']:
     f=f'r{r}_{k}_{obj}'
     arr[f+'_avg']=np.mean([arr[f+'_'+str(i)]for i in range(8460,8463)],axis=0)
 return arr,eff
def writes():
 out=[];pairs=[];tracker=set()
 for j in [0,2]:
  if j==2 and not Path('raw/H_push_response_2.npz').exists():continue
  data=scenes(j);samples=len(data['seed']);assert samples==1024
  assert not tracker&set(data['seed']);tracker.update(data['seed'])
  arr,eff=gather(j)
  for r in [1,2]:
   keys=[k for k in arr if k.startswith(f'r{r}_')]
   methods=[k[3:]for k in keys]
   for h in [0,1]:
    y,_=events(data,(h+1)*3)
    cond=y[:,r,0]
    for label,subset in [('all',np.ones(samples,bool)),('hit',cond),('noHit',~cond)]:
     n=sum(subset);w=boot_w(n,1800,s=89236+n)
     x=np.stack([arr[k][subset,h]for k in keys],1)
     assert np.isfinite(x).all()
     def col(m):return x[:,methods.index(m)]
     assert np.array_equal(col('undo'),col('native'))
     pts=bootmat(x,w)
     def diff(a,b):
      z=pts[:1,methods.index(a)]-pts[:1,methods.index(b)]
      return (z[0],*np.percentile(w@(col(a)-col(b))/n,[2.5,97.5]))
     for mi,(key,method) in enumerate(zip(keys,methods)):
      row=dict(split=j,rotation=90*r,steps=(h+1)*3,scope=label,N=n,method=method,**interval(pts[:,mi],'error'))
      for base,tag in [('native','gain'),('static','overHold'),('remapInput','overOracle')]:
       row.update(interval(diff(base,method),tag))
      row['beatsNative']=(col(method)<col('native')).mean()
      row['beatsHold']=(col(method)<col('static')).mean()
      if key in eff:
       amp,gap,proj=eff[key][subset,h].mean(0)
       row.update(move2=amp,gap2=gap,projection=proj/eff[f'r{r}_remapInput'][subset,h,0].mean())
      out.append(row)
     contrasts=[('contentDonor','rolledDonor'),('contentDonor','wrong'),('lastOnly','earlyOnly'),('contentDonor','actionOnly'),('contentDonor','static')]
     if j==2:
      contrasts.extend([(f'{k}_response_avg',f'{k}_content_avg')for k in ('content','act','both')])
      contrasts.extend([('content_response_avg','content_avg'),('both_response_avg','act_response_avg'),('both_response_avg','content_response_avg'),('both_response_avg','withAction_avg'),('both_response_avg','contentDonor')])
     for a,b in contrasts:
      pairs.append(dict(split=j,rotation=90*r,steps=(h+1)*3,scope=label,N=n,a=a,b=b,**interval(diff(b,a),'gain')))
 write('summary/H_push_write.csv',out);write('summary/H_push_pairs.csv',pairs)
 print([(r['method'],round(r['error'],5))for r in out if r['steps']==3 and r['scope']=='all' and r['rotation']==90 and r['split']==2 and (r['method'].endswith('avg')or '_'not in r['method'])])
if __name__=='__main__':
 if 'read'in sys.argv:readout()
 if 'write'in sys.argv:writes()
