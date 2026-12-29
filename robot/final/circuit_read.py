"""Use a distributed direction already read by the body forecaster. No visual or holding labels."""
from u_read import *
from lock_d2 import seal
from u_cards import UOBS
def declare():
 files=[P/'circuit.md',Path('final/circuit_read.py'),Path('final/circuit_score.py'),M/'u.pt',M/'u_rule.json',
         P/'lock_u_prediction.json',P/'lock_u_blind.json',P/'lock_u_design.json',P/'lock_d2_blind.json',P/'lock_w_blind.json',
         D/'droid2/hand_z.npz',D/'wrist/blind_z.npz',U/'holdout.npz',P/'u_split.json',P/'independent.json',P/'wrist.json',P/'u_cards.json']
 seal('circuit',files)
def expr(m,x,s,amount,mode='axis'):
 u=s[mode]
 return batch_write(m,x,amount[:,None]*u)
def batch_write(m,x,a):
 def run(v,b):return predict(m,v,lambda j,p:p+b if j==3 else p)
 return tuple(torch.cat(c)for c in zip(*(run(i,j)for i,j in zip(x.split(12),a.split(12)))))
def signed(ref,q):return q[:,-1]@ref['axis']-ref['threshold']
def midrule(v):
 z=v.mean()
 for _ in range(50):
  hi=v>z
  assert hi.any()and(~hi).any()
  z=(v[hi].mean()+v[~hi].mean())/2
 return z
@torch.inference_mode()
def build(m):
 X,Y,_,idx,_=cache('train')
 x=X[idx[:,:3]].float()
 assert len(x)==505
 w=m.sensor.weight
 norm=lambda t:t/t.norm()
 d=norm(w[2]-w[6])
 h=d.roll(7);h=norm(h-(h@d)*d)
 assert abs(float(d@h))<1.e-5
 _,s,b=batch_pred(m,x)
 z=b[:,-1]@d;mid=midrule(z)
 p=b[:,3]@d;pos=z>mid
 c=torch.stack([p[~pos].mean(),p[pos].mean()])
 q=dict(axis=d,ortho=h,threshold=mid,donors=c)
 t=[signed(q,expr(m,x,q,k-p)[2])for k in c]
 j=int(torch.minimum(-t[0],t[1]).argmax())
 stats=dict(direction=d.cpu().tolist(),orthogonal=h.cpu().tolist(),cutoff=float(mid),above=int(pos.sum()),means=c.cpu().tolist(),
     participation=float(1/d.pow(4).sum()),reference=j,span=[float(t[i][j])for i in range(2)],reversible=int(((t[0]<0)&(t[1]>0)).sum()),sha=digest(m))
 print('reference',j,stats['span'],stats['reversible'],stats['participation'])
 q.update(anchor=x[j:j+1].clone(),projection=p[j].clone(),sha=stats['sha'])
 save(M/'circuit.json',stats)
 torch.save(q,M/'circuit.pt')
 return q
def views(key):
 path={'d2':D/'droid2/hand_z.npz','w':D/'wrist/blind_z.npz','u':U/'holdout.npz'}[key]
 with np.load(path)as f:z=tensors(f['x'])
 if key=='d2':
  assert z.shape==(200,3,3,144,128)
  z=torch.cat((z[:,0],z[:,1],z[:,2,-1:]),1)
 assert z.shape==(200,7,144,128)
 return z
def sense(s):
 height=s[:,2]-.015/.13;open1=(.945-.5)/.44-s[:,6]
 return dict(height=height,gap=open1,rule=torch.minimum(height,open1))
def inquiry(m,z,q,pre=None,future=None):
 v,s,t=batch_pred(m,z);j=read(M/'u_rule.json')['rise']
 y=signed(q,t);w=t[:,3]@q['axis']
 o=dict(distributed=y,single=bit(t[:,-1],j),**sense(s),four=w,next_pose=s)
 if future is not None:o['vision']=(v-future).square().mean((1,2))
 if pre is not None:
  o['early']=signed(q,batch_pred(m,pre)[2])
  u=z.clone();u[:,0]=u[:,1];o['short']=signed(q,batch_pred(m,u)[2])
 for k in ['swap','same','ortho','neutral']:
  target=q['donors'][(y>0 if k=='same'else y<=0).long()]
  if k=='neutral':target=target*0+q['donors'].mean()
  dv=target-w
  a,c,b=expr(m,z,q,dv,'ortho'if k=='ortho'else 'axis')
  o[k]=signed(q,b);o[k+'_pose']=c
  o[k+'_effect']=(a-v).square().mean((1,2)).sqrt()
  if future is not None:o[k+'_vision']=(a-future).square().mean((1,2))
 return o
@torch.inference_mode()
def real():
 declare();m=loadu();q=build(m)
 out={}
 for key in ['d2','w','u']:
  z=views(key)
  d=inquiry(m,z[:,[2,4,5]],q,z[:,:3],z[:,6])
  out[key]={k:x.cpu().tolist()for k,x in d.items()}
  print('real',key,len(z),flush=True)
 save(R/'circuit_real.json',out)
 assert q['sha']==digest(m)
 seal('circuit_pred',[P/'lock_circuit.json',M/'circuit.json',M/'circuit.pt',R/'circuit_real.json'])
class Vision:
 def __init__(self):
  self.net=encoder()
  self.pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
  self.q=torch.load(M/'circuit.pt',map_location='cuda',weights_only=True)
  self.m=loadu()
  assert self.q['sha']==digest(self.m)
  with np.load(UOBS)as f:v=self.encode(f['examples']).reshape(32,2,3,144,128)
  r,o=[batch_pred(self.m,v[:,i])[2]for i in [0,1]]
  w=r[:,3]
  y,si,pc=separate(w);y=torch.as_tensor(y,device=w.device).bool()
  change=(o[:,:4]-r[:,:4]).square().mean((1,2)).sqrt()
  if change[y].median()<change[~y].median():y=~y
  a,b=w[~y].mean(0),w[y].mean(0)
  self.mid=(a+b)*.5;self.diff=(b-a)*.5
  self.stats=dict(above=int(y.sum()),sil=si,pc=pc,change=[float(change[mask].median())for mask in [~y,y]])
 def encode(self,v):
  parts=v.reshape(-1,2,128,128,3)
  z=torch.cat([project(batch(self.net,parts[i:i+12]),self.pca).half().float()for i in range(0,len(parts),12)])
  return z.reshape(-1,4,144,128)[:,[0,2,3]]
 def forward(self,v):
  m=self.m;q=self.q
  x=self.encode(v)
  o=inquiry(m,x,q)
  b=batch_pred(m,x)[2][:,3]
  r=((b-self.mid)@self.diff/self.diff.square().sum()).clamp(-1.4,1.4)
  a,c=q['donors'];dest=.5*(a+c)+.5*(c-a)*r
  o['projection']=r
  for name in ('write','remote','exposed'):
   fresh=name=='exposed';ref=x if fresh else q['anchor'].expand_as(x)
   before=b@q['axis']if fresh else q['projection']
   p=expr(m,ref,q,dest-before,'ortho'if name=='remote'else 'axis')
   o[name]=signed(q,p[2])
  return {k:s.cpu().tolist()for k,s in o.items() if s.ndim==1}
@torch.inference_mode()
def simul():
 declare()
 for k,v in read(P/'lock_circuit_pred.json').items():assert sha(Path(k))==v
 t=Vision()
 r=read(R/'u_live_pairs.json')
 assert len(r)==160
 selected=[i for i in r if i['called']]
 groups={}
 from operator3 import imagehash
 for j in range(0,len(selected),10):
  tests=selected[j:j+10];v=[]
  for row in tests:
   with np.load(D/'u_frames'/(row['id']+'.npz'))as f:a=f['frames']
   assert imagehash(a)==row['frame']
   v.append(a)
  result=t.forward(np.stack(v))
  for n,row in enumerate(tests):
   g={k:z[n]for k,z in result.items()};groups[row['id']]=g
   assert abs(g['single']-row['score']['raw'])<.004
 save(R/'circuit_sim.json',dict(stats=t.stats,records=groups))
 print('sim',len(groups),t.stats)
if __name__=='__main__':
 for arg in sys.argv[1:]:{'lock':declare,'real':real,'sim':simul}[arg]()

