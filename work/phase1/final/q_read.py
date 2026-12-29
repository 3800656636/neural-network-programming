"""Name a native predictive bit on the training set; freeze every score before viewing cross-camera judgments."""
from qnet import *
from u_read import bit,batch_pred
from circuit_read import sense,signed
from u_cards import UOBS
def model_eval(m,z,write=None):
 def one(x):
  v,s,b,g=m(x,write=write,details=True)
  return v[:,-1],s[:,-1],b,g
 r=tuple(torch.cat(k) for k in zip(*(one(x)for x in z.split(10))))
 assert (r[2].abs()==1).all()
 return r
def intervention(position,when):
 def change(i,b):
  if i!=when:return b
  a=b.clone();a[:,position]*=-1
  return a
 return change
@torch.inference_mode()
def select(m):
 X,Y,_,idx,_=cache('train')
 x=X[idx[:,:3]].float();real=body(Y,idx)
 assert len(idx)==505
 v,s,b,p=model_eval(m,x)
 gate=b[:,-1];w=m.sensor.weight[2]-m.sensor.weight[6]
 pred=s[:,2]-s[:,6];delta=pred-(real[:,2]-real[:,6])
 impact=((delta[:,None]-(gate-gate.mean(0))*w)**2-delta[:,None]**2).mean(0)
 j=int(impact.argmax());sign=1 if w[j]>0 else -1
 out=dict(bit=j,sign=sign,impact=impact.tolist(),proportion=((gate>0).float().mean(0)).tolist(),positive=int((sign*gate[:,j]>0).sum()),
     weights=w.tolist(),sha=digest(m),members=len(idx),active=int((gate.max(0).values>gate.min(0).values).sum()))
 print('native choice',j,sign,out['positive'],out['active'],round(float(impact[j]),4),flush=True)
 save(M/'q_choice.json',out)
 return out
def audit(m,x,q,pre=None,future=None,allbits=False):
 p=q['bit'];sign=q['sign']
 v,s,b,g=model_eval(m,x)
 d=dict(decision=sign*b[:,-1,p],rank=sign*g[:,-1,p],four=sign*b[:,3,p],pose=s)
 assert torch.equal((d['decision']>0),(d['rank']>0))
 if future is not None:d['visual']=(v-future).square().mean((1,2))
 if pre is not None:
  x0=x.clone();x0[:,0]=x0[:,1]
  for tag,history in [('early',pre),('short',x0)]:
   r=model_eval(m,history)
   d[tag]=sign*r[2][:,-1,p];d[tag+'_rank']=sign*r[3][:,-1,p]
 controls=[]
 for j in range(16):
  if not allbits and j not in [p,(p+7)%16]:continue
  u,w,a,h=model_eval(m,x,intervention(j,3))
  if j!=p:controls.append(((a[:,-1,p]!=b[:,-1,p]).float()))
  if j!=p and j!=(p+7)%16:continue
  k='swap'if j==p else 'remote'
  d[k]=sign*a[:,-1,p];d[k+'_rank']=sign*h[:,-1,p]
  d[k+'_pose']=w;d[k+'_state']=(u-v).square().mean((1,2)).sqrt()
  if future is not None:d[k+'_visual']=(u-future).square().mean((1,2))
 if allbits:assert len(controls)==15
 d['flip_ref']=torch.stack(controls,1).mean(1)
 u,w,a,h=model_eval(m,x,intervention(p,4))
 assert (a[:,-1,p]==-b[:,-1,p]).all()
 d['last_pose']=w;d['last_state']=(u-v).square().mean((1,2)).sqrt()
 if future is not None:d['last_visual']=(u-future).square().mean((1,2))
 return d
@torch.inference_mode()
def examine():
 lock()
 for name in ['q_trained','circuit_pred']:
  for path,v in read(P/f'lock_{name}.json').items():assert sha(Path(path))==v
 m=loadq();q=select(m)
 with np.load(Q/'x.npz')as f:z=tensors(f['x'])
 assert z.shape==(200,7,144,128)
 x=z[:,[2,4,5]]
 d=audit(m,x,q,z[:,:3],z[:,6],True)
 u=loadu()
 r=torch.load(M/'circuit.pt',map_location='cuda',weights_only=True)
 assert digest(u)==r['sha']
 _,s,b=batch_pred(u,x)
 d.update(distributed=signed(r,b),single=bit(b[:,-1],read(M/'u_rule.json')['rise']),**sense(s))
 assert all(t.shape[0]==200 and torch.isfinite(t).all()for t in d.values())
 assert digest(m)==q['sha']
 save(R/'q_read.json',{k:t.cpu().tolist()for k,t in d.items()})
 seal('q_pred',[P/'lock_q_trained.json',P/'lock_circuit_pred.json',M/'q_choice.json',Q/'x.npz',R/'q_read.json'])
 print('locked 200',len(d),flush=True)
class Branch:
 def __init__(self):
  self.net=encoder()
  self.pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
  self.m=loadq()
  self.q=read(M/'q_choice.json')
  assert self.q['sha']==digest(self.m)
 def forward(self,v):
  raw=v.reshape(-1,2,128,128,3)
  z=torch.cat([project(batch(self.net,raw[i:i+12]),self.pca).half().float()for i in range(0,len(raw),12)])
  x=z.reshape(-1,4,144,128)[:,[0,2,3]]
  d=audit(self.m,x,self.q)
  return {k:d[k].tolist()for k in ('decision','swap','remote','rank','four','swap_rank','remote_rank','swap_state','remote_state')}
@torch.inference_mode()
def simul():
 from operator3 import imagehash
 t=Branch();d=read(R/'u_live_pairs.json')
 assert len(d)==160
 obs=[row for row in d if row['called']]
 signals={}
 for i in range(0,len(obs),10):
  v=[];sub=obs[i:i+10]
  for row in sub:
   with np.load(D/'u_frames'/(row['id']+'.npz'))as f:x=f['frames']
   assert imagehash(x)==row['frame']
   v.append(x)
  z=t.forward(np.stack(v))
  for j,q in enumerate(sub):signals[q['id']]={k:a[j]for k,a in z.items()}
 save(R/'q_sim.json',signals)
 print('sim observations',len(signals),flush=True)
if __name__=='__main__':simul()if 'sim'in sys.argv else examine()

