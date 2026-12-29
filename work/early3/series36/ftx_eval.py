from sr_score import *
o=Path('flowtransfer')
def bank(key,k0=24,k1=216,p='e'):
 return np.concatenate([np.load(o/f'{p}{k}.npz')[key]for k in range(k0,k1,8)])
w=boot_w(192,6000)
def stat(v,m,key):
 n=m.reshape(192,-1).sum(1);a=(v*m).reshape(192,-1).sum(1)
 b=np.einsum('ij,j->i',w,n)
 return interval([a.sum()/n.sum(),*np.percentile((np.einsum('ij,j->i',w,a))/b,[2.5,97.5])],key)
def grading(p='e'):
 code=np.load(o/f'{p}24.npz')['names'].tolist();loss=bank('cost',p=p)
 act=loss[:,[0,1],[0,2]].argmin(2)
 truth=points(judge('y')[:,[0,2]]);target=truth[:,:,-1]
 motion=dist(target,points(judge('old'))[:,None])
 t=dist(truth[:,:,:8],target[:,:,None])
 err=t[np.arange(192)[:,None,None],np.arange(2)[None,:,None],act]
 seal=np.load(root/'sealed.npz')
 assert np.array_equal(act[:,:,0],seal['actions'][:,1,[0,2],0])
 meta=[];rows=[]
 for j,key in enumerate(code):
  for dom in ['both','boost','retreat']:
   mask=(motion>=0)
   if dom=='boost':mask[:,1]=False
   if dom=='retreat':mask[:,0]=False
   for split,m in [('all',mask),('moved',mask&(motion>=5))]:
    rec=dict(method=key,domain=dom,split=split,n=m.sum())
    for nm,val in dict(error=err[:,:,j],saved=err[:,:,0]-err[:,:,j],pct=100.*(err[:,:,j]<=5),gain=100.*(err[:,:,j]<=5)-100.*(err[:,:,0]<=5),change=100.*(act[:,:,0]!=act[:,:,j])).items():
     rec.update(stat(val,m,nm))
    meta.append(rec)
    if split=='all'and (dom=='both'or key in ['flow','null']):print(key,dom,*[round(rec[k],3)for k in ['error','saved','saved_lo','saved_hi','pct','change']])
 for i,j in np.ndindex(192,2):
  rows.append(dict(i=i,domain=['boost','retreat'][j],motion=motion[i,j],**{key:err[i,j,h]for h,key in enumerate(code)},**{key+'_id':act[i,j,h]for h,key in enumerate(code)}))
 write(o/(p+'_task.csv'),rows);write(o/(p+'_scores.csv'),meta)
def readout():
 y=judge('y')[:,1,:8];old=judge('old');h=judge('contact')[:,1,:8]
 duration=h[:,:,1:].sum(-1)
 travel=np.linalg.norm(center(y)-center(old)[:,None],axis=-1)
 angle=np.abs(np.angle(np.exp(1j*(y[...,4]-old[:,None,4]))))
 i,j=np.triu_indices(8,1)
 R=bank('read');results=[]
 for k,key in enumerate(['grid','back','center','shuffled','white']):
  x=R[:,:,k] if k<4 else readpart('before',24,216)[:,0]
  out=[]
  for c,metric in enumerate([duration,-duration,travel,angle]):
   diff=metric[:,i]-metric[:,j]
   mask=h[:,i,0]&h[:,j,0]&(abs(diff)>1e-5)
   order=(x[:,i,c]-x[:,j,c])*diff
   item=stat(100.*(order>0)+50.*(order==0),mask,'pct')
   results.append(dict(method=key,word=c,n=mask.sum(),**item));out.append(round(item['pct'],2))
  print('reader',key,out)
 write(o/'read.csv',results)
if __name__=='__main__':
 grading();readout()


