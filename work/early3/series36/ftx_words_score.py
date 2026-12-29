from ftx_eval import *
dest=Path('../../../outputs/命题控制跨背景迁移')
W=np.load(o/'words.npz')
loss=W['scores']
act=loss.argmin(2)
cal=W['cal'][1::3].mean((0,1))
assert np.array_equal(act[:,1,0,0],np.load(root/'sealed.npz')['actions'][:,1,1,0])
for p,s,j in [('e',0,'flow'),('b',1,'flow_offset')]:
 x=bank('cost',p=p)[:,:,1]
 idx=np.load(o/f'{p}24.npz')['names'].tolist().index(j)
 assert np.array_equal(x[:,:,:,idx].argmin(2),act[:,1,s][:,[3,2]])
names=['无词','持续','短暂','平移']
truth=points(judge('y')[:,1]);err=dist(truth[:,:8],truth[:,8,None])
e=err[np.arange(192)[:,None,None],act[:,1]]
base=e[:,0,0];ok=base<=5; f=e[:,1]
summary=[]
def show(kind,x):
 good=x<=5
 r=dict(method=kind,n=good.sum(),pct=good.mean()*100,err=x.mean(),recovered=(good&~ok).sum(),lost=(~good&ok).sum(),**stat(100.*good-100.*ok,np.ones(192,bool),'gain'))
 summary.append(r)
 print(kind,*[round(float(r[k]),2)for k in ['n','pct','err','recovered','lost','gain_lo','gain_hi']])
for s in [0,1]:
 print('cal',cal[s])
 for j,name in enumerate(names):
  show(('流匹配' if not s else '流匹配加反馈')+'_'+name,e[:,s,j])
  print('same goals',np.sum(act[:,:,s,j].std(1)==0))
 print('one distinct',np.sum(np.ptp(act[:,1,s],1)==0))
 show('仅三词事后选优_'+str(s),e[:,s,1:].min(1))
 show('三词及无词事后选优_'+str(s),e[:,s].min(1))
 show('按预测目标距离选词_'+str(s),e[np.arange(192),s,loss[:,1,:,s,:].min(1).argmin(-1)])
show('三词加反馈或完全不写的事后上限',np.minimum(f[:,1:].min(1),base))
show('所有8种状态事后上限',e.min((1,2)))
show('直接选8个候选动作的事后上限',err.min(1))
print('unreachable', (err.min(1)>5).sum(),'no success with any 8',((err.min(1)<=5)&(e.min((1,2))>5)).sum())
print('brief vs offset',stat((1.*(f[:,2]<=5)-1.*(f[:,0]<=5))*100,np.ones(192,bool),'diff'))
write(dest/'三条指令与筛选上限.csv',summary)
write(dest/'逐场指令差异.csv',(dict(i=i,seed=v,**{f'{s}_{name}':e[i,s,j]for s in (0,1)for j,name in enumerate(names)},oracle=err[i].min())for i,v in enumerate(judge('seed'))))
from math import comb
indices=np.c_[act[:,1,0,0],act[:,1,1,1:]]
distinct=np.array([len(set(row)) for row in indices])
p=np.array([1. if hit else 1.-comb(7-int(n),int(m)-1)/comb(7,int(m)-1) for hit,n,m in zip(ok,(err<=5).sum(1),distinct)])
real=np.minimum(f[:,1:].min(1),base)<=5
print('random controlled',p.sum(),p.mean(),stat(100*(real-p),np.ones(192,bool),'diff'))
print('missed',((err.min(1)<=5)&~real).sum())
print('needed all',np.sum((f[:,1:]<=5).all(1)))

