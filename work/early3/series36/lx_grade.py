from stats36 import *
from le_score import points,dist
from sr_score import center
o=Path('lex2');W=boot_w(256,6000).astype(float)
names=np.load(o/'vocab.npz')['names']
def ci(x,f=None):
 x=np.array(x,float)
 if f is None:f=np.ones(256,bool)
 if not f.any():return [np.nan]*3
 w=W[:,f];u=w.sum(1)
 return [x[f].mean(),*np.percentile((w@x[f])[u>0]/u[u>0],[2.5,97.5])]
def judge(key):return np.concatenate([np.load(o/'labels'/f'y{k}.npz')[key]for k in range(640,896,8)])
def load_all():
 y=judge('y');old=judge('old');ct=judge('contact')[:,:16];ids=judge('seed')
 assert len(set(ids))==256
 z=points(y);err=dist(z[:,:16],z[:,16:]);moved=dist(points(old),z[:,16])
 d=y[:,:16];m=np.linalg.norm(center(d)-center(old)[:,None],axis=-1)
 ang=abs(np.rad2deg(np.angle(np.exp(1j*(d[:,:,4]-old[:,None,4])))))
 n=ct[:,:,:3].sum(2);l=ct[:,:,3:].sum(2)
 now=n>0;later=l>0;keep=now&later;short=now&~later;delay=~now&later;avoid=~now&~later
 def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-9)
 a=np.load(o/'actions.npz')['a']
 u=unit(a[:,:,:9].mean(2));v=unit(d[:,:,:2]-old[:,None,:2])
 dot=(u*v).sum(-1);cross=u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
 goals=np.stack([keep,short,now&(m>=5),now&(ang>=3),now&(ang>=3),now&(m>=5)&(ang<=1),now&(ang>=3)&(m<=5),
 keep,short,delay,avoid,now&(m>=15),now&(m>0)&(m<=5),keep&(m>=15),n>l,l>n,
 (abs(cross)>.8),dot>.85,dot<-.55,cross<-.35,cross>.35],2)
 return ids,err,moved,goals,dict(m=m,ang=ang,now=now,n=n,l=l,dot=dot,cross=cross,mag=np.linalg.norm(a[:,:,-1],axis=-1))
def task(err,moved):
 def field(key):return np.concatenate([np.load(o/'trace'/f'field{k}.npz')[key]for k in range(640,896,8)])
 keys=np.load(o/'pick.npz')['keys'].tolist();choice=int(np.load(o/'pick.npz')['choice'])
 cost=field('cost');rows=[];print('selected',keys[choice])
 ix=cost.argmin(2)
 white=np.load(o/'white.npz')['cost'].argmin(1)
 x=np.arange(256)
 base=err[x,ix[:,0]]
 for cat,f in [('all',moved>=0),('moving',moved>=5)]:
  for name,j in [*zip(keys,ix.T),('white',white),('oracle',err.argmin(1))]:
   e=err[x,j];h=e<=5;r=dict(method=name,subset=cat,n=f.sum(),hits=h[f].sum())
   for k,v in [('err',e),('gain',base-e),('rate',h),('pp',100*((h*1)-(base<=5)*1))]:r.update(interval(ci(v,f),k))
   rows.append(r)
   if cat=='all':print(name,r['hits'],*[round(r[k],3)for k in ['err','rate','pp','pp_lo','pp_hi']])
 write(o/'tasks.csv',rows)
def pair_score(x,good):
 v=x[:,:,None]-x[:,None,:]
 count=good.sum((1,2))
 out=((1.*(v>0)+.5*(v==0))*good).sum((1,2))/count.clip(1)
 return out,count>0
def assess(goals,u):
 m,ang,now,mag=[u[t]for t in ['m','ang','now','mag']]
 def diff(v):return v[:,:,None]-v[:,None,:]
 def pair(a,b):return a[:,:,None]&b[:,None,:]
 touch=pair(now,now);samesize=abs(diff(mag))<.001
 rot=touch&(diff(ang)>=3)&(abs(diff(m))<=2)
 tr=touch&(diff(m)>=5)&(abs(diff(ang))<=1)
 hard={0:pair(goals[:,:,0],goals[:,:,1]),1:pair(goals[:,:,1],goals[:,:,0]),2:tr,3:rot,4:rot,5:tr,6:rot,
 7:pair(goals[:,:,7],goals[:,:,8]),8:pair(goals[:,:,8],goals[:,:,7]),9:pair(goals[:,:,9],goals[:,:,10]),
 10:pair(goals[:,:,10],goals[:,:,9]),11:pair(goals[:,:,11],goals[:,:,12]),12:pair(goals[:,:,12],goals[:,:,11]),
 13:pair(goals[:,:,13],goals[:,:,7]&~goals[:,:,13]),14:pair(goals[:,:,14],goals[:,:,15]),15:pair(goals[:,:,15],goals[:,:,14]),
 16:pair(goals[:,:,16],abs(u['dot'])>.85),17:pair(goals[:,:,17],goals[:,:,18]),18:pair(goals[:,:,18],goals[:,:,17]),
 19:pair(goals[:,:,19],goals[:,:,20]),20:pair(goals[:,:,20],goals[:,:,19])}
 rows=[];writes=[];summary=[]
 for s in [0,1]:
  pred=np.load(o/f'scores{s}.npz');w=np.load(o/f'write{s}.npz')
  keys=w['keys'].tolist();er=w['err'].astype('d');src=w['donor'];x=np.arange(len(src))
  print('s',s,'term N strict fine coarse graph same-size goal random active')
  for i,name in enumerate(names[:21]):
   g=goals[:,:,i];pr=dict(s=s,name=name,random=g.mean(),ceiling=g.any(1).mean())
   for key in pred.files:
    a=pred[key][128:]
    if a.shape[-1]<=i:continue
    z=a[:,:,i];h=g[x,z.argmax(1)]
    pr.update(interval(ci(h),'hit_'+key))
    pr.update(interval(ci(h-g.mean(1)),'better_'+key))
    for j,test in [('all',pair(g,~g)),('strict',hard[i]),('mag',hard[i]&samesize)]:
     r,f=pair_score(z,test);pr['n_'+j]=int(f.sum());pr.update(interval(ci(r,f),j+'_'+key))
     if key=='score' and j=='strict':baseline=r
     if key=='coarse' and j=='strict':pr.update(interval(ci(baseline-r,f),'fine_gain'))
   rows.append(pr)
   print(name,pr['n_strict'],*[round(pr[key]*100,1)for key in ['strict_score','strict_coarse','strict_graph','mag_score','hit_score','random']],(w['active'][:,i]>0).sum())

   for method,other,bad in [('sparse','swap','scramble'),('last','lastswap','lastscramble'),('literal','other','other')]:
    a,b,c=map(keys.index,[method,other,bad])
    f=(src[:,i]!=0)
    if method=='literal':f=f&(w['active'][:,i]>0)
    z=er[:,i];e=z[:,a];nearest=g[x,w['near'][:,i,a]]
    row=dict(s=s,name=name,mode=method,n=f.sum(),active=(w['active'][:,i]>0).sum())
    for key,t in [('gain',z[:,0]-e),('swap',z[:,b]-e),('site',z[:,c]-e),('projection',w['align'][:,i,a]),('goal',nearest),('goal_gain',nearest*1.-g[x,w['near'][:,i,0]])]:
     row.update(interval(ci(t,f),key))
    writes.append(row)
  for method,other,bad in [('sparse','swap','scramble'),('last','lastswap','lastscramble'),('literal','other','other')]:
   a,b,c=map(keys.index,[method,other,bad]);f=src!=0
   if method=='literal':f=f&(w['active']>0)
   z=er;e=z[:,:,a];row=dict(s=s,mode=method,n=f.sum())
   for key,t in [('base',z[:,:,0]),('gain',z[:,:,0]-e),('swap',z[:,:,b]-e),('site',z[:,:,c]-e),('projection',w['align'][:,:,a])]:
    row.update(interval(ci((t*f).sum(1)/f.sum(1).clip(1),f.any(1)),key))
   summary.append(row)
   print(method,*[round(row[k],6)for k in ['base','gain','gain_lo','gain_hi','swap','site','projection']])
 write(o/'read.csv',rows);write(o/'write.csv',writes);write(o/'summary.csv',summary)
if __name__=='__main__':
 ids,err,moved,goals,u=load_all()
 task(err,moved);assess(goals,u)

