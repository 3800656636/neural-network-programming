"""Exploratory one-shot deployment of one language-side temporal prior on clean real recordings.
Closed grammar: IF a mode changed in last four completed intervals THEN add upward tendency.
Past native state is read separately. Only images, the previous committed mode and fixed virtual
response directions are passed to the estimator. No future commands, state labels or arm pose.
"""
from vision_directions import *
from real_read import read_segment
from offline_stats import conf,savecsv
from match_axes import moments,mean
def trigger(ix,h):
 # At command j, responses j-1 and older have completed. No current or future mode.
 stable=np.zeros(len(ix),dtype=bool)
 for i in np.unique(ix[:,0]):
  w=np.flatnonzero(ix[:,0]==i);s=h[w]
  for j in range(3,len(w)):
   # Accept a single switch only after the previous mode held for at least two observations.
   stable[w[j]]=any((s[k]!=s[k-1]) and (s[k-1]==s[k-2])for k in range(max(2,j-4),j))
 return stable
def get_up():
 # No use of reference poses or scoring key. Virtual probe routes have been shuffled by
 # the simulator. The low-level router implements anonymous basis vectors in device coordinates.
 g=mean(moments(np.load(M/'anonymous_motion.npy')))
 scores=g@np.array([-1.,1.,-1.,1.])
 chosen=int(abs(scores).argmax());direction=1 if scores[chosen]>0 else -1
 assert np.allclose(scores,read(M/'match_axes.json')['language_scores'])
 return chosen,direction
def routing():
 # Same random wiring as the input ports of blind_axes.py. Kept below the semantic interface.
 return np.eye(3)[:,np.random.default_rng(481627).permutation(3)]*np.random.default_rng(975124).choice([-1,1],size=3)
COL=['neutral','prior','inverse','wrong','continue','both','both_inv','direct','carry_direct','one_other','two_other','combo_wrong','reset_vertical']
def mse(m,x,y,code,prior_gain,prev):
 n=len(x);a=x.new_zeros((n,3,4,7));a[:,:,:,6]=.5
 p=m(x,a)[0][:,-1]
 parts=[]
 for j in range(3):
  u=a.clone();u[:,-1,:,j]=.45
  H=m(x,u)[1][:,-1];u[:,-1,:,j]=-.45
  G=m(x,u)[1][:,-1];parts.append((H-G)*.5)
 V=torch.stack(parts,1);pos=V.square().mean((1,3)).topk(32).indices
 B=torch.stack([fetch(v,pos)for v in parts],1)
 def transform(k):return (B*k[...,None,None]).sum(1)
 # Prior strength is fixed at half a virtual unit. Continued motion uses the already locked dev gain.
 lifts=transform(code)*prior_gain
 cont=transform(prev)
 def w(d,shift=0):return apply(m,x,a,pos,d,off=shift)
 target=a.clone();target[:,-1,:,:3]=prior_gain*.45*code
 orig=m(x,target)[0][:,-1]
 target[:,-1,:,:3]+=.45*prev[:,None]
 mixed=m(x,target)[0][:,-1]
 orth=[i for i in range(3)if abs(float(code[i]))<.5]
 other=[w(B[:,i]*prior_gain) for i in orth]
 repl=cont+transform((prior_gain-(prev*code).sum(-1,keepdim=True))*code)
 vals=[p,w(lifts),w(-lifts),w(lifts,53),w(cont),w(cont+lifts),w(cont-lifts),orig,mixed,*other,apply_separate(m,x,a,pos,cont,lifts),w(repl)]
 return torch.stack([diff(q,y)for q in vals],1)
def apply_separate(m,x,a,s,base,wrong):
 # Negative position control for the second ingredient only. Extra off-target sites make it diagnostic.
 def patch(k,h):
  if k!=4:return h
  index=lambda i:i[...,None].expand(-1,-1,h.shape[-1])
  return h.scatter_add(1,index(s),base).scatter_add(1,index((s+53)%144),wrong)
 return m(x,a,patch)[0][:,-1]
@torch.inference_mode()
def main():
 g=read(M/'vision_gain.json')
 gain=.50
 axis,sign=get_up()
 code=tensors(routing()[:,axis]*sign)
 m=real_model();assert digest(m)==g['sha']
 ix,X=read_segment(80,100);z=np.load(M/'Cstate.npz')
 mode=(X-z['mu'])@z['q']>float(z['offset']);run=trigger(ix,mode)
 # Only lagged coefficients from the already saved camera-only inverse computation.
 data=np.load(R/'vision_only.npz');d=dict(zip(data['cols'],data['rows'].T))
 np.testing.assert_array_equal(data['rows'][:,:2],ix)
 prev=np.stack([d['previous'+str(i)]for i in range(3)],1)*g['gain']
 for j in range(3):
  np.testing.assert_allclose(prev[ix[:,1]>0,j],d['coef'+str(j)][np.flatnonzero(ix[:,1]>0)-1]*g['gain'])
 # Use full trajectory windows for the two always-available baselines. Measurements enter the scoring stage only.
 yp=np.stack([d['carry']if k in ['continue','both','both_inv','carry_direct','combo_wrong','reset_vertical']else d['neutral']for k in COL],1)
 out=[];t0=time.time()
 for i in range(80,100):
  with np.load(L/f'real/ep{i}.npz')as f:Z=tensors(f['x'])
  active=np.flatnonzero(run&(ix[:,0]==i))
  for start in range(0,len(active),8):
   sel=active[start:start+8];st=torch.as_tensor(ix[sel,1],device=Z.device,dtype=torch.long)
   x=Z[st[:,None]+torch.arange(3,device=Z.device)];y=Z[st+3]
   a=mse(m,x,y,code,gain,tensors(prev[sel])).cpu().numpy()
   np.testing.assert_allclose(a[:,0],d['neutral'][sel],rtol=.0003,atol=1.e-6)
   np.testing.assert_allclose(a[:,4],d['carry'][sel],rtol=.0003,atol=1.e-6)
   yp[sel]=a
  print('episode',i,'active',len(active),round(time.time()-t0,1),flush=True)
  frozen=(ix[:,0]==i)&(ix[:,1]>0)
  v=yp[active].mean(0)if len(active)else [None]*len(COL)
  out.append(dict(episode=i,n=frozen.sum(),events=len(active),**dict(zip(COL,yp[frozen].mean(0))),**dict(zip(['active_'+c for c in COL],v))))
 assert digest(m)==g['sha']
 savecsv(R/'prior_episodes.csv',out)
 np.savez_compressed(R/'prior_predictions.npz',ix=ix,run=run,values=yp,cols=COL)
 ck={}
 for scope in ['','active_']:
  xx=[r for r in out if not scope or r['events']]
  avg={k:np.array([r[scope+k]for r in xx])for k in COL}
  mean0={k:v.mean()for k,v in avg.items()}
  changes={k:conf(avg[base]-avg[k])for k,base in [('prior','neutral'),('both','continue'),('inverse','neutral'),('wrong','neutral'),('both_inv','continue'),('direct','neutral'),('carry_direct','continue'),('one_other','neutral'),('two_other','neutral'),('combo_wrong','continue'),('reset_vertical','continue')]}
  ck[scope or 'all']=dict(means=mean0,changes=changes)
  print(scope,'results',[(k,round(float(v['mean']),7),v['improved'],v['worse'])for k,v in changes.items()],flush=True)
 dump(R/'prior.json',dict(windows=int(run.sum()),port=axis,sign=sign,amplitude=gain,statistics=ck))
if __name__=='__main__':main()
