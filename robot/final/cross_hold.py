"""Leave DROID C frozen. Recover local native rules on DROID and in simulation.
Outputs are locked before the new blind comparison. No annotation files are read here.
"""
from real_bind import *
from holding import traces,separate
from encode import encoder,batch
from prepare import project
from droid_extra import X,clamp4
import time,sys
@torch.inference_mode()
def d_encode():
 net=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 for key in ('cam','hand'):
  f=X/(key+'_z.npz')
  if f.exists():continue
  n=len(read(P/'independent.json'));out=[]
  for i in range(n):
   with np.load(X/key/(str(i)+'.npz')) as d:seq=d['rgb']
   assert len(seq)==18
   z=project(batch(net,seq.reshape(-1,2,*seq.shape[-3:])),pca)
   out.append(z.half().cpu().numpy().reshape(3,3,144,128))
   if (i+1)%50==0:print('encoded',key,i+1,flush=True)
  np.savez(f,x=np.stack(out))
def getmode(m,x,op,key):
 p,h,g,s=collection(m,x);hh=collection(m,op)[1]
 labels,sil,pc1=separate(h[:,-1]);y=torch.tensor(labels.astype(bool),device=x.device)
 gaps=(h-hh).square().mean((1,2,3)).sqrt()
 if gaps[y].median()<gaps[~y].median():y=~y
 # Use raw probabilities here, as in the original LIBERO transfer.
 rule=dict(gate=selector(g[:,-1],y),neuron=selector(h[:,-1],y),slot=selector(s,y))
 j=rule['gate']['at'][0]
 donors=torch.stack([h[~y,3,j].mean(0),h[y,3,j].mean(0)])
 info=dict(name=key,sha=digest(m),n=len(x),pos=int(y.sum()),pc1=pc1,silhouette=sil,
           open=[float(gaps[u].median()) for u in [~y,y]],**rule,donors=donors.tolist())
 return info,h,g,s
def calibrate(k,m):
 orig=read(P/'episodes_fit.json')
 x=[];op=[];width=[]
 e,i,S,A=data()
 for row in orig:
  if row['start']==0 or row['end']+10>=row['n']:continue
  z=frames(row['ep'],k)
  j=(row['t']-1)//4;a=(clamp4(row['n'],row['end']+12)-1)//4
  if a<=j or j<2:continue
  x.append(z[j-2:j+1]);op.append(z[a-2:a+1])
  # Only for a separately marked sensor-guided diagnostic.
  width.append(float(S[e==row['ep']][row['t'],-1]))
 x=tensors(np.stack(x));op=tensors(np.stack(op))
 rule,h,g,s=getmode(m,x,op,k)
 y=tensors(width)<.945
 rule['sensor_neuron']=selector(h[:,-1],y);rule['sensor_gate']=selector(g[:,-1],y)
 rule['sensor_n']=int(y.sum())
 return rule
def display(q):
 print(q['name'],q['n'],q['pos'],q['silhouette'],q['gate'],q['neuron']['at'],flush=True)
@torch.inference_mode()
def trainonly():
 m=real_model()
 for k in ['ep','wrist']:
  q=calibrate(k,m);display(q);save(M/f'cbind_{k}.json',q)
 for t in ['cup','pan']:
  x,ids=traces(t,'fit')
  q=getmode(m,x[:,:3],x[:,4:],t)[0]
  display(q);save(M/f'cbind_{t}.json',q)
def intervene_gate(m,x,base,donors,spec,logits=False,future=None):
 p,h,g,s=collection(m,x);j=spec['at'][0];n=len(x)
 def readout(G):return bit(gate_log(G)if logits else G,spec)
 code=(base>0).long()
 result={}
 if future is not None:result['before_error']=(p-future).square().mean((1,2)).tolist()
 donor=tensors(donors)
 for mode in ('swap','remote','same','rotate'):
  diff=donor[code if mode=='same'else 1-code]-h[:,3,j]
  if mode=='rotate':diff=diff.roll(79,1)
  site=(j+53)%144 if mode=='remote'else j
  adr=torch.full((n,1),site+432,dtype=torch.long,device=x.device)
  preds=[];Gs=[]
  for i in range(0,n,10):
   a=adr[i:i+10];prog=Program(a,diff[i:i+10,None],torch.ones_like(a,dtype=x.dtype))
   q,_,G,_=evaluate(m,x[i:i+10],prog)
   preds.append(q);Gs.append(G[:,-1])
  v=readout(torch.cat(Gs))
  result[mode]=v.tolist()
  if future is not None:
   result[mode+'_error']=(torch.cat(preds)-future).square().mean((1,2)).tolist()
   result[mode+'_site_error']=(torch.cat(preds)[:,j]-future[:,j]).square().mean(1).tolist()
 return result
def scoreall(m,x,k,origin='ep',future=None,causal=True):
 prior=read(M/f'droid_{origin}.json')
 d=read(M/f'cbind_{k}.json')
 assert prior['sha']==d['sha']==digest(m)
 p,h,g,s=collection(m,x);q=named(h,g,s,prior)
 q.update(local_gate=bit(g[:,-1],d['gate']),local_neuron=bit(h[:,-1],d['neuron']),local_slot=bit(s,d['slot']))
 if 'sensor_gate'in d:q.update(sensor_gate=bit(g[:,-1],d['sensor_gate']),sensor_neuron=bit(h[:,-1],d['sensor_neuron']))
 tests={}
 if causal:
  tests['local_gate']=intervene_gate(m,x,q['local_gate'],d['donors'],d['gate'],False,future)
  tests['blind']=intervene_gate(m,x,q['blind'],prior['blind_donors'],prior['blind'],True,future)
 return dict(scores={k:r.tolist()for k,r in q.items()},tests=tests)
@torch.inference_mode()
def real():
 m=real_model()
 for view,key in [('cam','ep'),('hand','wrist')]:
  with np.load(X/(view+'_z.npz'))as f:z=tensors(f['x'])
  assert z.shape==(200,3,3,144,128)
  d=scoreall(m,z[:,1],key,key,z[:,2,-1])
  d['pre']=scoreall(m,z[:,0],key,key,causal=False)['scores']
  save(R/f'prospective_{view}.json',d)
  print('finished',view,flush=True)
@torch.inference_mode()
def simulation():
 m=real_model()
 for t in ['cup','pan']:
  for split in (['verify','stop']if t=='cup'else ['verify','new']):
   x,ids=traces(t,split)
   d=scoreall(m,x[:,:3],t,'ep',x[:,3])
   d['ids']=ids.tolist()
   save(R/f'transfer_C_{t}_{split}.json',d)
   print('finished',t,split,flush=True)
@torch.inference_mode()
def callframes():
 m=real_model();E=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 X=[];index=[]
 for j in range(69230,69290):
  for k in [0,1]:
   uid=f'call_{j}_{k}_0'
   f=D/'precondition'/f'{uid}.npz'
   if not f.exists():continue
   with np.load(f)as a:z=a['frames']
   X.append(project(batch(E,z.reshape(-1,2,*z.shape[-3:])).half().float(),pca).half().float())
   index.append(uid)
 x=torch.stack(X)
 ans=scoreall(m,x,'cup','ep');ans['ids']=index
 save(R/'transfer_C_call.json',ans)
 print('call n',len(index),flush=True)
if __name__=='__main__':
 for r in sys.argv[1:]:
  {'encode':d_encode,'fit':trainonly,'sim':simulation,'real':real,'loop':callframes}[r]()

