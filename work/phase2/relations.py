"""Exploratory after primary score inspection. Symbolic operators over all native
propositions. These operators are code, not algorithms attributed to the network."""
from search import *
def ops(z):
 # same temporal / adjacency library for each address family incl input & untrained controls
 v=z.float()
 B,T,D=v.shape
 p=v[:,:int(.60*T)]
 sd=p.var(1,unbiased=False).mean(1).sqrt().clamp_min(1.e-5)
 distance=lambda q:q.square().mean(-1).clamp_min(1.e-12).sqrt()
 feats=[];keys=[]
 def put(n,x):feats.append(x);keys.append(n)
 for j,a in enumerate([p,v]):
  deltas=[];local=[]
  for h in range(3,min(33,a.shape[1]//2)):
   d=distance(a[:,h:]-a[:,:-h])
   deltas.append(d.mean(1))
   width=max(4,T//8)
   e=F.pad(d.cumsum(1),(1,0))
   if d.shape[1]>=width:local.append(((e[:,width:]-e[:,:-width])/width).amin(1))
  for typ,arr in [('global',deltas),('local',local)]:
   low=torch.stack(arr,1).amin(1)
   put(f'return_{j}_{typ}',low)
   put(f'return_norm_{j}_{typ}',low/sd)
 for h in [1,2,4,8,14]:
  if T-h<=int(.6*T):continue
  d=distance(v[:,h:]-v[:,:-h])
  for i,r in enumerate((d,d[:,int(.6*T):])):
   for stat,b in [('mean',r.mean(1)),('max',r.amax(1)),('std',r.std(1,unbiased=False))]:
    put(f'lag{h}_{i}_{stat}',b)
    put(f'lag{h}_{i}_{stat}_norm',b/sd)
 put('distance_from_average',distance(v-v.mean(1,keepdim=True)).amax(1))
 put('level',v.mean((1,2)))
 put('spread',sd)
 out=torch.stack(feats,1)
 return torch.cat([out,pool(v)],1),keys+[k+str(j) for k in ['avg','std','max','min','peakdiff']for j in range(D)]
@torch.no_grad()
def get(m,x,st,shuffle=False):
 rows=[]
 for i in range(0,len(x),96):
  v=tensor(x[i:i+96],st)
  _,h=m(v)
  if shuffle:
   for r in range(len(h)):
    h[r]=h[r][:,torch.randperm(h[r].shape[1],device='cuda')]
  values=[];names=[]
  for r,a in enumerate([v,*h]):
   q,ks=ops(a)
   values.append(q);names.extend([str(r-1)+'/'+k for k in ks])
  rows.append(torch.cat(values,1).cpu().numpy())
 return np.concatenate(rows),np.array(names)
def run(name):
 d=data(name);folder=Path('out')/name
 w=d['program']
 words=np.stack([d['cal_words'][k]for k in w],1)
 m,st=loadnet(folder,'circuit')
 torch.manual_seed(9170);other=Circuit(d['train'].shape[-1]).eval().cuda()
 scores={};info={}
 for model,arm in [(m,'trained'),(other,'untrained')]:
  v,keys=get(model,d['cal'],st)
  t,_=get(model,d['test'],st)
  if arm=='trained':noise,_=get(model,d['test'],st,True)
  allowed=['input','trained'] if arm=='trained' else ['untrained']
  for key in allowed:
   ids=np.array([a.startswith('-1/') if key=='input' else int(a.split('/')[0])>0 for a in keys])
   a,b,z=readbest(v[:,ids],t[:,ids],words)
   cuts=np.array([np.quantile(a[:,i],1-d['rate'][k])for i,k in enumerate(w)])
   def classify(x):
    z=(x-cuts)/np.maximum(a.std(0),1e-6)
    return np.c_[z,z.min(1)]
   scores[key]=classify(b)
   info[key]=dict(addresses=keys[ids][z['address']].tolist(),threshold=cuts,sign=z['sign'],cal_correlation=z['cal_correlation'])
   if key=='trained':scores['shuffled']=classify(noise[:,ids][:,z['address']]*z['sign'])
 save(folder/'relations_bindings.json',info)
 np.savez_compressed(folder/'relations_predictions.npz',**scores)
 save(folder/'relations_lock.json',dict(code=sha(Path(__file__)),predictions=sha(folder/'relations_predictions.npz'),bindings=sha(folder/'relations_bindings.json')))
 report={}
 for arm,y in scores.items():
  report[arm]={k:score(d['truth'][k],y[:,i],y[:,i]>0) for i,k in enumerate(w+['program']) if k in d['truth']}
 save(folder/'relations_summary.json',report)
 print(name,info['trained']['addresses'],{k:round(v['program']['ba'],4)for k,v in report.items()},flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name)

