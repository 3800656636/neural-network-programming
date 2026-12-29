"""Select one existing gate. Motor-feedback-aided selections are separate diagnostics.
Run before grading the blinded sample. Never accesses the second camera or its annotations.
"""
from wrist_net import *
from holding import separate,selector,bit,Program
from cross_hold import real_model,scoreall
def query(m,x,release=False,program=None):
 a=x.new_zeros(len(x),3,4,7);a[...,6]=1
 if release:a[:,-1,:,6]=-1
 p,h,g,s=m(x,a,program)
 return p[:,-1],h,g[...,1],s
def record(m,x,release=False):
 return tuple(torch.cat(v)for v in zip(*(query(m,r,release)for r in x.split(10))))
def sampled():
 q=fitplan();meta,(_,_,S,G,U,A)=metadata()
 a=[];op=[];yp=[];index={r['ep']:r for r in q['episodes']if r['split']=='train'}
 f=None;ix=-1
 for ev in q['events']:
  j=ev['ep']
  if j!=ix:
   with np.load(paths(index[j])) as fh:f=fh['x']
   ix=j
  k=(ev['t']-1)//4;u=(clamp4(ev['n'],ev['end']+12)-1)//4
  assert k>=2 and u>k and u<len(f)
  a.append(f[k-2:k+1]);op.append(f[u-2:u+1])
  offset=meta[j]['dataset_from_index'];t=offset+ev['t']
  # A separate *weak calibration* label, not used in the main unsupervised arm.
  yp.append((A[t]-G[t]>.07)and(S[t,2]-S[offset+ev['pre'],2]>.015))
 return tensors(np.stack(a)),tensors(np.stack(op)),tensors(yp).bool()
def modes(h,opened):
 y,sil,pc=separate(h[:,-1]);y=torch.as_tensor(y,device=h.device).bool()
 diff=(opened-h).square().mean((1,2,3)).sqrt()
 if diff[y].median()<diff[~y].median():y=~y
 return y,dict(n=len(y),positive=int(y.sum()),sil=sil,pc=pc,shift=[float(diff[v].median())for v in [~y,y]])
def projector(x,y):
 b=x.mean(0);a=x.flatten(1)-b.flatten()[None]
 gram=a@a.T;norm=gram.diag().mean()
 reg=gram+torch.eye(len(y),device=a.device)*norm*.35
 c=torch.linalg.solve(reg,2.*y.float()-1.)
 return dict(average=b,coef=a.T@c,bias=float(2*y.float().mean()-1))
def linear(x,model):
 return (x-model['average']).flatten(1)@model['coef']+model['bias']
def group(h,g,s,y):
 gate=selector(g[:,-1],y);neuron=selector(h[:,-1],y);slot=selector(s,y)
 basis=torch.stack([h[~y].mean(0),h[y].mean(0)])
 return dict(gate=gate,neuron=neuron,slot=slot,basis=basis)
def readvals(h,g,s,d):
 mid=d['basis'][:,-1].mean(0);delta=d['basis'][1,-1]-mid
 return dict(gate=bit(g[:,-1],d['gate']),neuron=bit(h[:,-1],d['neuron']),slot=bit(s,d['slot']),
             mode=((h[:,-1]-mid)*delta).flatten(1).sum(1)/delta.square().sum().clamp_min(1.e-9))
@torch.inference_mode()
def fit():
 m=loadw();x,op,proxy=sampled()
 p,h,g,s=record(m,x);open_h=record(m,op)[1];y,stat=modes(h,open_h)
 del open_h
 d=dict(sha=digest(m),auto=group(h,g,s,y),motor=group(h,g,s,proxy),
     ridge_v=projector(h[:,-1],proxy),ridge_z=projector(x[:,-1],proxy))
 _,hs,gs,ss=record(m,x,True)
 d['response']=group(hs-h,gs-g,s,y)
 torch.save(d,M/'wrist_rules.pt')
 s=dict(sha=d['sha'],statistics=stat,mechanical_count=int(proxy.sum()))
 for k in ['auto','motor','response']:s[k]={t:d[k][t]for t in ['gate','neuron','slot']}
 save(R/'wrist_bind.json',s)
 print('frozen',stat,s['auto']['gate'],flush=True)
def rules(m):
 r=torch.load(M/'wrist_rules.pt',map_location='cuda',weights_only=True)
 assert digest(m)==r['sha'];return r
def basic(m,x,r):
 p,h,g,s=record(m,x);_,oh,og,_=record(m,x,True)
 vals={}
 for name in ['auto','motor','response']:
  if name=='response':v=readvals(oh-h,og-g,s,r[name]);v.pop('slot')
  else:v=readvals(h,g,s,r[name])
  vals.update({name+'_'+k:a.tolist()for k,a in v.items()})
 vals['motor_linear_V']=linear(h[:,-1],r['ridge_v']).tolist()
 vals['motor_linear_Z']=linear(x[:,-1],r['ridge_z']).tolist()
 return vals,(p,h,g,s)
def causality(m,x,actual,q,packed,r,key,read='gate'):
 p,h,g,s=packed
 site=r[key][read]['at'][0]
 y=(tensors(q[key+'_'+read])>0).long()
 out=dict(base_error=(p-actual).square().mean((1,2)).tolist(),
          base_site=(p[:,site]-actual[:,site]).square().mean(1).tolist())
 for tag in ['swap','same','remote','rotate','four','four_remote','four_same']:
  start=0 if 'four'in tag else 3
  val=r[key]['basis'][(y if 'same'in tag else 1-y),start:4,site]-h[:,start:4,site]
  if tag=='rotate':val=val.roll(79,-1)
  j=(site+53)%144 if 'remote'in tag else site
  adr=(torch.arange(start,4,device=x.device)*144+j)[None].expand(len(x),-1)
  preds=[];scores=[]
  for a in range(0,len(x),10):
   ad=adr[a:a+10];t=val[a:a+10];pr=Program(ad,t,torch.ones_like(ad,dtype=t.dtype))
   z,v,f,_=query(m,x[a:a+10],False,pr)
   scores.append(bit(f[:,-1]if read=='gate'else v[:,-1],r[key][read]));preds.append(z)
  z=torch.cat(preds)
  out[tag]=dict(score=torch.cat(scores).tolist(),forecast=(z-actual).square().mean((1,2)).tolist(),local=(z[:,site]-actual[:,site]).square().mean(1).tolist())
 return out
@torch.inference_mode()
def predict():
 m=loadw();r=rules(m)
 with np.load(W/'blind_z.npz')as f:X=tensors(f['x'])
 assert X.shape==(200,7,144,128)
 # No future feature fed to the condition. X[:,6] is only used for offline forecasting error.
 pre=X[:,:3];x=X[:,3:6]
 vals,packed=basic(m,x,r)
 d=dict(outputs=vals,interventions={})
 for key in ['auto','motor']:
  for read in ['gate','neuron']:
   d['interventions'][key+'_'+read]=causality(m,x,X[:,6],vals,packed,r,key,read)
 d['pre']=basic(m,pre,r)[0]
 mc=real_model()
 d['legacy']=scoreall(mc,x,'wrist','wrist',X[:,6])
 d['legacy_pre']=scoreall(mc,pre,'wrist','wrist',causal=False)['scores']
 save(R/'wrist_test_output.json',d)
 print('predictions sealed',len(x),flush=True)
if __name__=='__main__':
 fit();predict()

