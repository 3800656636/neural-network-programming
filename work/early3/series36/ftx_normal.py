from ftx_eval import *
s=np.load(root/'sealed.npz')
a=s['actions'][:,:,1]
pick={'white':a[:,0,0],'checks':a[:,1,0],'auto':a[:,1,s['auto'][1,1]],'raw_continue':a[:,1,1]}
cal={}
for p in ['e','b']:
 names=np.load(o/f'{p}0.npz')['names'].tolist()
 loss=bank('cost',p=p)[:,:,1]
 fit=bank('cost',0,24,p)[1::3].mean((0,2))
 assert np.array_equal(loss[:,0,:,0].argmin(-1),a[:,1,0])
 for method in (['raw','flow'] if p=='e' else ['offset','flow_offset','feedback','flow_feedback']):
  k=names.index(method)
  for i,word in enumerate(['move','brief']):
   tag=method+('_'+word if 'flow' in method or method=='raw' else '')
   pick[tag]=loss[:,i,:,k].argmin(1)
   cal[tag]=fit[i,k]
 cal['checks']=fit[0,0]
truth=points(judge('y')[:,1]);err=dist(truth[:,:8],truth[:,8,None])
z={k:err[np.arange(192),v]for k,v in pick.items()}
base=(z['checks']<=5)*100.
rows=[]
for k,t in z.items():
 hit=(t<=5)*100.
 r=dict(method=k,calibration=cal.get(k,''),n=len(t),hits=int((t<=5).sum()),pct=hit.mean(),error=t.mean(),wins=int((hit>base).sum()),lost=int((hit<base).sum()),**stat(hit-base,np.ones(len(t),bool),'pp'))
 print(k,r['hits'],*[round(r[x],2)for x in ['pct','error','pp_lo','pp_hi','wins','lost']],cal.get(k,''))
 rows.append(r)
write('../../../outputs/命题控制跨背景迁移/只换背景.csv',rows)
