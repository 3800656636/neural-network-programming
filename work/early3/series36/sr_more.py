from sr_score import *
def main():
 W=boot_w(192,6000).astype(float)
 def mean(x,sel):
  x=np.where(sel,x,0.);d=W@sel;ok=d>0
  return [x.sum()/sel.sum(),*np.percentile((W@x)[ok]/d[ok],[2.5,97.5])]
 seal=np.load(root/'sealed.npz')
 target=points(judge('y')[:,1,-1]);old=points(judge('old'));move=dist(target,old)
 res=np.load(root/'armlock.npz')
 arms=points(np.concatenate([np.load(root/'judge'/f'arms{k}.npz')['end']for k in range(24,216,8)]))
 ae=dist(arms,target[:,None,None]);rows=[]
 for j,arm in enumerate(['Panda','KUKA']):
  a=seal['actions'][:,0,1]
  baseline=ae[np.arange(192),j,a[:,0]]
  for group,mask in [('all',move>=0),('moved',move>=5)]:
   for code in range(4):
    err=ae[np.arange(192),j,a[:,code]]
    rec=dict(arm=arm,group=group,code=code,selected=int(res['fixed'][j]==code),n=mask.sum(),err=err[mask].mean(),base=baseline[mask].mean(),**interval(mean(baseline-err,mask),'gain'),pct=100*(err[mask]<=5).mean(),base_pct=100*(baseline[mask]<=5).mean())
    rows.append(rec)
    if rec['selected']:print(arm,group,code,*[round(rec[k],4)for k in ['base','err','gain_lo','gain_hi','base_pct','pct']])
 write(root/'arms.csv',rows)
 # Read native propositions to choose what to do using only a two-word query. No target frame.
 x=readpart('before',24,216);y=judge('y')[:,1,:8]
 count=judge('contact')[:,1,:8].sum(-1);m=np.linalg.norm(center(y)-center(judge('old'))[:,None],axis=-1)
 turn=np.abs(np.angle(np.exp(1j*(y[...,4]-judge('old')[:,None,4]))))
 r=[];i=np.arange(len(m));detail=[]
 for s in [0,1]:
  acts=x[:,s,:,:4].argmax(1)
  for k,w in enumerate(['持续','短暂','平移','偏转']):
   for label,val in [('steps',count),('move',m),('turn',turn)]:
    picked=val[i,acts[:,k]]
    ref=val.mean(1)
    summary=dict(table=s,word=w,metric=label,actual=picked.mean(),uniform=ref.mean(),**interval(mean(picked-ref,i>=0),'gain'))
    r.append(summary)
    if not s:print(w,label,round(picked.mean(),3),round(ref.mean(),3))
  for metric,v in [('duration',count),('travel',m),('rotation',turn)]:
   pair=v[i,acts[:,0]]-v[i,acts[:,1]]
   detail.append(dict(table=s,metric=metric,**interval(mean(pair,i>=0),'gap')))
 write(root/'commands.csv',r);write(root/'contrast.csv',detail)
 # Matched paired comparisons including all wrong programs (no selection).
 cost=dist(points(judge('y')[:,:,:8]),points(judge('y')[:,:,-1])[:,:,None])
 cmd=seal['actions'][:,0]
 err=cost[i[:,None,None],np.arange(3)[None,:,None],cmd]
 rows=[]
 for j,correct in [(0,3),(2,2)]:
  for q in range(7):
   v=err[:,j,q]-err[:,j,correct]
   rows.append(dict(domain=j,code=q,**interval(mean(v,i>=0),'gain'),err=err[:,j,q].mean(),changed=(cmd[:,j,0]!=cmd[:,j,q]).sum()))
 write(root/'allcodes.csv',rows)
if __name__=='__main__':main()
