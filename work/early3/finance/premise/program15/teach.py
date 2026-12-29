"""Learned program library. The user supplies two 20-day windows, not addresses."""
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
from world import *
import argparse
class Teach:
 def __init__(self,n):
  self.n=n;self.net=netof(n)
  a=np.load(n+'.npz');self.c=T(a['c']);self.k=len(self.c);self.t=float(a['temp'])
  tr=np.load(n+'_train.npz');self.P=tr['P'];self.A=tr['known'];self.test=tr['test']
  self.pred=tr['Y'][:,:self.k].copy()
  self.pred[self.test]=np.load(n+'_forecast.npz')['T3'][:,:self.k]
  self.pairs=np.load(n+'_forecast.npz')['pairs'][:,:self.k]
  self.slots=a['slot']
 @torch.inference_mode()
 def read(self,x):
  return ar(soft(trace(self.net,x)[2][:,3],self.c,self.t))
 def compile(self,current,example):
  goal=example-current
  # Don't use either of the two most enriched destination units as a direct operand.
  blocked=goal.argsort()[-2:]
  ok=~np.isin(self.P,blocked).any(1)
  q=self.test[ok[self.test]]
  ix=self.A[ok[self.A]]
  length=(self.P>=0).sum(1)
  groups=[ix[length[ix]==1],ix[length[ix]==2],q]
  def pick(z):return z[((self.pred[z]-goal)**2).sum(1).argmin()]
  picks=[pick(g)for g in groups]
  picks.append(pick(np.array([0]+picks)))
  picks.append(q[((self.pairs[ok[self.test]]-goal)**2).sum(1).argmin()])
  picks.append(pick(np.array([0]+picks[:2])))
  return self.P[picks]
 @torch.inference_mode()
 def apply(self,x,Q):
  h,m,v=trace(self.net,x);base=self.net.read(m[:,4].reshape(-1,2,2,self.net.d))
  m=m[:,0].reshape(-1,2,2,self.net.d)
  for r in range(3):
   m,_=self.net.step(h,m)
   ids=np.flatnonzero(Q[:,r]>=0);idx=Q[ids,r]
   if len(ids):m.flatten(1,2)[ids,self.slots[idx]]=self.c[idx]
  y,g=self.net.step(h,m)
  return ar(soft(g.flatten(1,2),self.c,self.t)),ar((self.net.read(y)-base).mean(1))*100
 def run(self,x,ref):
  cur=self.read(x);target=self.read(ref)
  codes=np.stack([self.compile(a,b)for a,b in zip(cur,target)])
  before=np.linalg.norm(cur-target,axis=1)
  for j,name in enumerate(['单步','双步','三步','自动','二阶推算','至多两步']):
   post,bp=self.apply(x,codes[:,j]);after=np.linalg.norm(post-target,axis=1)
   yield name,before,after,codes[:,j],bp
def demo():
 p=argparse.ArgumentParser();p.add_argument('--max-steps',type=int,choices=[2,3],default=3);p.add_argument('--model',choices=names,default=names[0]);p.add_argument('--example',type=float,nargs=20);p.add_argument('--current',type=float,nargs=20)
 p.add_argument('--index',type=int,default=0,choices=range(110),metavar='0..109')
 a=p.parse_args();ref,x=getexamples()
 row=a.index
 X=x[[row]]if a.current is None else np.asarray([a.current],dtype='f')
 R=ref[[row]]if a.example is None else np.asarray([a.example],dtype='f')
 if not np.isfinite(X).all() or not np.isfinite(R).all():raise ValueError('需要有限数值')
 print('目标是靠近示范窗口的第四轮命题分布。距离越小越接近。')
 for name,b,c,seq,bp in Teach(a.model).run(X,R):
  if name==('自动'if a.max_steps==3 else '至多两步'):
   print('自动选定',int((seq[0]>=0).sum()),'步，原距离 %.5f，执行后 %.5f'%(b[0],c[0]))
   print('实际更接近示范'if c[0]<b[0]-1e-6 else '未改善')
   print('预测位置和尺度的平均变化（基点）',np.round(bp[0],4))
def getexamples():
 v=D['extra'].reshape(11,2,10,20);return v[:,0].reshape(-1,20),v[:,1].reshape(-1,20)
def evaluate():
 ref,x=getexamples();rows=[]
 for n in names:
  for name,b,c,seq,bp in Teach(n).run(x,ref):
   for i in range(len(c)):
    rows.append(dict(net=n,index=i,method=name,before=b[i],after=c[i],program='/'.join(map(str,seq[i])),length=(seq[i]>=0).sum(),loc_bp=bp[i,0],scale_bp=bp[i,1]))
 save('imitation',rows)
 for m in ['单步','双步','三步','自动','二阶推算','至多两步']:
  r=[v for v in rows if v['method']==m];b=np.array([u['before']for u in r]);c=np.array([u['after']for u in r])
  print(m,len(r),b.mean(),c.mean(),1-c.mean()/b.mean(),sum(c<b-1e-6),sum(c>b+1e-6),np.bincount([u['length']for u in r]))
if __name__=='__main__':demo()



