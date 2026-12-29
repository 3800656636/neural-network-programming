"""Pre-specified comparison: unpaired graph, conditional flow, calibrated graph, interventions.
No task outcome labels consumed before a prediction file has been locked."""
from net import *
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
import itertools,io
def save(p,v):
 p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x):return (x-x.mean(0))/np.maximum(x.std(0),1.e-6)
def corr(a,b):return norm(a).T@norm(b)/len(a)
def pool(z):
 # Neuron statistics. No event templates, time indices or truth supplied.
 return torch.cat([z.mean(1),z.std(1),z.amax(1),z.amin(1),z.diff(dim=1).abs().amax(1)],1)
def score(y,s,p):
 y=np.asarray(y).astype(bool);p=np.asarray(p).astype(bool)
 pair=y.any() and (~y).any()
 return dict(n=len(y),positive=int(sum(y)),called=int(sum(p)),correct=int(sum(y==p)),
  acc=float((y==p).mean()),tp=int(sum(y&p)),tn=int(sum(~y&~p)),
  ba=float(.5*((y[p|~p][y]==p[y]).mean()+(~p[~y]).mean())) if pair else None,
  auc=float(roc_auc_score(y,s)) if pair else None)
def matrix(y):
 a=np.corrcoef(y,rowvar=False)
 return np.nan_to_num(a)
def aff(y,c):
 # Standardized signed channels -> cluster response.
 a,b=c
 return norm_with(y,a)@b
def norm_with(x,a):return (x-a[0])/np.maximum(a[1],1e-6)
def cluster(x,k):
 a=x.mean(0),x.std(0)
 z=norm_with(x,a)
 idx=KMeans(n_clusters=k,n_init=12,random_state=7).fit_predict(z.T)
 mat=np.eye(k)[idx]
 mat/=mat.sum(0,keepdims=True).clip(1)
 return (a,mat),idx
def match(emb,g):
 # all 8! bijections; relative edge agreement. No calibration examples or word pairs.
 k=len(emb);assert k==8
 r,c=np.triu_indices(k,1)
 def unit(a):return (a-a.mean())/max(1e-6,np.linalg.norm(a-a.mean()))
 A=unit((emb@emb.T)[r,c]);B=matrix(g)
 # mutual information of median-binarized cluster activations
 h=(g>np.median(g,axis=0)).astype(float)
 mi=0
 for x in [h,1-h]:
  for y in [h,1-h]:
   j=x.T@y/len(h); m=np.outer(x.mean(0),y.mean(0))
   mi=mi+j*np.log((j+1e-10)/(m+1e-10))
 strength=B+mi
 q=unit(strength[r,c]); t=np.zeros_like(B);t[r,c]=q;t+=t.T.copy()
 p=np.array(list(itertools.permutations(range(k))))
 val=t[p[:,r],p[:,c]]@A
 best=p[val.argmax()]
 return best,dict(mapping=best,objective=float(val.max()),gap=float(val.max()-np.partition(val,-2)[-2]),correlation=B,mi=mi)
def flow(emb,assignment):
 # Conditional flow matching from linguistic PCA coordinates to neural cluster one-hots.
 torch.manual_seed(3001)
 u,s,_=np.linalg.svd(emb,full_matrices=False)
 x=torch.tensor(u*s,device='cuda',dtype=torch.float)
 y=torch.eye(len(x),device='cuda')[torch.as_tensor(assignment,device='cuda')]
 f=nn.Sequential(nn.Linear(17,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,8)).cuda()
 opt=torch.optim.AdamW(f.parameters(),lr=.006)
 for _ in range(360):
  t=torch.rand(len(x),1,device='cuda');start=x+.06*torch.randn_like(x)
  pred=f(torch.cat([start*(1-t)+t*y,t,x],1))
  loss=(pred-(y-start)).square().mean()
  opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():
  a=x.clone()
  for i in range(24):a=a+f(torch.cat([a,torch.full((len(a),1),i/24,device='cuda'),x],1))/24
  return a.cpu().numpy(),dict(weights=f.state_dict(),inputs=x.cpu(),assignment=assignment.tolist())
def loadnet(folder,key):
 state=torch.load(folder/(key+'.pt'),weights_only=True,map_location='cuda')
 cls=Circuit if key=='circuit' else Plain
 model=cls(state['shape'][2]).cuda().eval().requires_grad_(False)
 model.load_state_dict(state['weights'])
 return model,state
def tensor(x,st):
 return ((torch.as_tensor(x,dtype=torch.float,device='cuda')-st['mean'])/st['std']).clamp(-10,10)
@torch.no_grad()
def features(m,x,st):
 feats=[]
 for i in range(0,len(x),64):
  b=tensor(x[i:i+64],st)
  _,h=m(b);feats.append(torch.stack([pool(h[0]),pool(h[-1])]).cpu().numpy())
 return np.concatenate(feats,1)
def readbest(v,t,words):
 align=corr(words,v)
 loc=np.abs(align).argmax(1);sign=np.where(align[np.arange(len(loc)),loc]>=0,1,-1)
 return v[:,loc]*sign,t[:,loc]*sign,dict(address=loc,sign=sign,cal_correlation=np.abs(align[np.arange(len(loc)),loc]))
def compressed(m,ids,active):
 # Cut the last transition's outputs, keeping a backwards cone of admitted channels.
 # first projection is retained, each subsequent transition uses packed submatrices.
 layers=[]
 prev=np.arange(D)
 for r in range(1,R+1):
  use=ids if r==R else active[r]
  rows=torch.tensor(use,device='cuda',dtype=torch.long)
  columns=torch.tensor(np.r_[prev,prev+D,np.arange(2*D,3*D)],device='cuda')
  def lin(op):return op.weight[rows][:,columns].contiguous(),op.bias[rows]
  layers.append((lin(m.gate),lin(m.val),torch.tensor([np.where(prev==j)[0][0] for j in use],device='cuda')))
  prev=use
 return dict(layers=layers,stem=(m.stem.weight,m.stem.bias))
def execute(code,x):
 s=h=F.linear(x,*code['stem']).tanh()
 for r,(gate,val,res) in enumerate(code['layers']):
  z=torch.cat([h,lag(h,1<<r),s],-1)
  h=h[:,:,res]
  h=h+F.linear(z,*gate).sigmoid()*(F.linear(z,*val).tanh()-h)
 return h
def pick(x,addresses,polarity):
 return pool(x)[:,addresses]*polarity
def take(pack,x,addresses,polarity):
 return torch.cat([pick(execute(pack,b),addresses,polarity)for b in x.split(48)]).cpu().numpy()
def subgraph(m,x,w,polarity):
 ids=np.unique(w%D)
 addr=torch.tensor([int(i//D)*len(ids)+int(np.flatnonzero(ids==i%D)[0]) for i in w],device='cuda')
 sign=torch.tensor(polarity,device='cuda',dtype=torch.float)
 # Rank channels by their propagated sensitivities in actual intermediate tensors.
 b=x[:80].detach().requires_grad_()
 pred,h=m(b)
 zz=pick(h[-1],w,sign)
 grad=torch.autograd.grad(((zz-zz.detach().mean(0))**2).sum(),h[1:R])
 imp=np.stack([(g*v.detach()).abs().mean((0,1)).cpu().numpy() for g,v in zip(grad,h[1:R])])
 with torch.no_grad():
  x=x[:min(len(x),192)]
  reference=pick(m(x)[1][-1],w,sign).cpu().numpy()
  path=[]
  for width in [8,16,32,48,64]:
   active={R:ids}
   for r in range(R-1,0,-1):
    active[r]=np.union1d(active[r+1],np.argsort(-imp[r-1])[:width])
   pack=compressed(m,ids,active)
   pred=take(pack,x,addr,sign)
   agreements=np.diag(corr(reference,pred))
   path.append(dict(width=width,agreement=agreements))
   if agreements.min()>=.97:break
  return pack,addr,sign,dict(kept=active,importance=imp,search=path)
def patch_test(m,x,addr,sign,sel,wordscore):
 # Intervention: write the opposing calibration centroid at one upstream state,
 # compare with an identical perturbation at a different site and re-run to output.
 x=x[:192]
 with torch.no_grad():
  raw,hs=m(x);site=int(sel);off=(site+31)%D
  v=hs[R-1][:,:,site];lab=torch.tensor(wordscore[:len(x)]>np.median(wordscore[:len(x)]),device=x.device)
  delta=torch.where(lab[:,None],v[~lab].mean(0),v[lab].mean(0))-v
  ref=pool(hs[-1])[:,int(addr)]*sign
  out={}
  for k,i in [('chosen',site),('wrong',off)]:
   def edit(h):
    a=h.clone();a[:,:,i]+=delta;return a
   y,h=m(x,{R-1:edit})
   b=pool(h[-1])[:,int(addr)]*sign
   out[k]=dict(site=i,response_change=float((b-ref).abs().mean()),prediction_change=float((y-raw).square().mean()),
     loss_increase=float((y-x).square().mean()-(raw-x).square().mean()))
  return out
@torch.no_grad()
def feedback(m,x,proxies,p0,ids):
 # teacher signal only from weak named descriptors on calibration samples.
 # use disjoint calibration halves to estimate high/low prototype and test how
 # much a write to the masked predictor reduces error vs an inverted write.
 n=min(224,len(x)//2);left=x[:n];right=x[-n:]
 src=m(left)[1][-2]
 masked=right.clone();masked[:,2::4]=0
 target=right[:,2::4]
 h=m(masked)[1][-2]
 losses=[];weights=[];writes=[]
 for j in range(proxies.shape[1]):
  cut=np.median(proxies[:n,j])
  y=torch.as_tensor(proxies[:n,j]>cut,device='cuda')
  z=torch.as_tensor(proxies[-n:,j]>cut,device='cuda')
  assert y.any() and (~y).any()
  a=src[y].mean((0,1));b=src[~y].mean((0,1));axis=(a-b)*.5
  writes.append(axis.cpu().numpy())
  row=[]
  for i in range(8):
   sel=torch.tensor(np.mean((ids==i).reshape(-1,D),axis=0),device='cuda',dtype=h.dtype)
   sel=sel/sel.amax().clamp_min(.01)
   diff=(2*z.float()[:,None,None]-1)*axis*sel
   def err(s):
    p=m(masked,{R-1:lambda t:t+s*diff})[0][:,2::4]
    return (p-target).square().mean((1,2))
   row.append(float((err(-1)-err(1)).mean()))
  losses.append(row)
 delta=np.array(losses)
 # bounded iterations, not an optimality guarantee. prior from flow, updates from write effects only
 p=torch.tensor(p0*3,dtype=torch.double).softmax(1)
 step=torch.tensor(delta/np.maximum(np.abs(delta).max(1,keepdims=True),1e-9))
 for i in range(12):
  weights.append(p.numpy())
  q=(p.log()+step).softmax(1)
  if (q-p).abs().max()<.001:break
  p=q
 return p.numpy(),dict(write_gain=delta,iterations=weights,posterior=p.numpy(),axis=np.array(writes))
def evaluate(name):
 folder=Path('out')/name
 data0=data(name)
 train,cal,test=[data0[k]for k in ('train','cal','test')]
 keys=list(data0['cal_words'])
 prog=data0['program'];ii=[keys.index(a) for a in prog];assert len(set(ii))==2
 rates=np.array([data0['rate'][k] for k in prog])
 assert len(keys)==8
 proxy=np.stack([data0['cal_words'][k]for k in keys],1).astype('d')
 emb=np.stack([np.load('out/words.npz')[k] for k in keys])
 assert np.isfinite(proxy).all() and np.all(proxy.std(0)>1.e-9)
 W=proxy[:,ii]
 record=dict(name=name,program=prog,keys=keys,calibration=len(cal),training=len(train),test=len(test),rate=rates,meta=data0['meta'])
 pred={};arms={}
 def add(label,a,b,info=None):
  assert np.isfinite(a).all() and np.isfinite(b).all() and a.shape==(len(cal),2) and b.shape==(len(test),2)
  cuts=np.array([np.quantile(row,1-rate)for row,rate in zip(a.T,rates)])
  z=(b-cuts)/np.maximum(a.std(0),1e-8)
  out=np.c_[z,z.min(1)]
  pred[label]=out
  arms[label]=dict(threshold=cuts,info=info)
 def best(label,v,t):
  a,b,info=readbest(v,t,W);add(label,a,b,info)
  return info
 print(name,'start',flush=True)
 m,state=loadnet(folder,'circuit')
 x=tensor(cal,state)
 raw,v=features(m,cal,state);rawte,t=features(m,test,state)
 _,e=features(m,cal,state);assert np.allclose(e,v)
 best('stem',raw,rawte)
 # Direct input features as additional control
 def base(x):
  return torch.cat([pool(tensor(b,state))for b in np.array_split(x,max(1,len(x)//80))]).cpu().numpy()
 best('input',base(cal),base(test))
 if 'controls'in data0:
  bas,bt=[np.stack([data0[k][word]for word in prog],1)for k in ('cal_controls','controls')]
  add('human',bas,bt)
 plain,s=loadnet(folder,'plain')
 pc=features(plain,cal,s)[1];pt=features(plain,test,s)[1]
 best('transformer',pc,pt)
 record.update(params={'plain':s['params'],'circuit':state['params']},losses={'plain':s['losses'],'circuit':state['losses']})
 opt=best('native',v,t)
 w,sign=opt['address'],opt['sign']
 cm,ci=cluster(v,8)
 g,gt=aff(v,cm),aff(t,cm)
 best('cluster',g,gt)
 mapping,record['graph']=match(emb,g)
 add('text_graph',g[:,mapping[ii]],gt[:,mapping[ii]])
 f,code=flow(emb,mapping)
 torch.save(code,folder/'flow.pt')
 add('flow',g@f[ii].T,gt@f[ii].T)
 record['flow_agreement']=int((f.argmax(1)==mapping).sum())
 print(name,'graph and flow',flush=True)
 p,log=feedback(m,x,proxy,f,ci)
 pol=np.where(corr(proxy,g)>=0,1.,-1.)
 read=(pol*p)[ii].T
 add('feedback',g@read,gt@read)
 np.savez_compressed(folder/'translation.npz',**log,centering=cm[0][0],scale=cm[0][1],membership=cm[1],flow=f,proxy=proxy,graph_read=read,cal_centers=g,words=np.array(keys))
 pack,addr,sgn,trace=subgraph(m,x,w,sign)
 record['cone']=trace
 a=take(pack,x,addr,sgn)
 b=take(pack,tensor(test,state),addr,sgn)
 # Retain the full model decision boundary when exporting the circuit.
 add('extracted',v[:,w]*sign,b)
 record['isolated_agreement']=float(np.mean((pred['extracted']>0)==(pred['native']>0)))
 record['program_agreement']=float(np.mean((pred['extracted'][:,-1]>0)==(pred['native'][:,-1]>0)))
 record['component_correlations']=np.diag(corr(t[:,w]*sign,b))
 record['patch']={k:patch_test(m,x,int(j),float(p1),j%D,W[:,u])for u,(j,p1,k)in enumerate(zip(w,sign,prog))}
 torch.save(dict(code=pack,address=addr,sign=sgn,mean=state['mean'],std=state['std'],cuts=torch.tensor(arms['extracted']['threshold']),program=prog),folder/'export.pt')
 record['readouts']=arms
 save(folder/'bindings.json',record)
 np.savez_compressed(folder/'predictions.npz',**pred)
 # freeze all outputs before evaluation. Labels never enter training, nomination, writing or threshold selection.
 lock={k:sha(folder/k)for k in ['circuit.pt','plain.pt','flow.pt','export.pt','bindings.json','translation.npz','predictions.npz']}
 lock['source']=sha(Path(__file__))
 save(folder/'locked.json',lock)
 print(name,'predictions locked',flush=True)
 labels=data0['truth']
 groups=np.asarray(data0['groups'])
 np.savez_compressed(folder/'audit.npz',groups=groups,**labels)
 metrics={}
 for arm,z in pred.items():
  metrics[arm]={k:score(labels[k],z[:,i],z[:,i]>0)for i,k in enumerate(prog+['program']) if k in labels}
  metrics[arm]['per_group']={}
  for j in np.unique(groups):
   use=(groups==j)
   if use.sum()>=8:
    metrics[arm]['per_group'][str(j)]=score(np.asarray(labels['program'])[use],z[use,-1],z[use,-1]>0)
 save(folder/'summary.json',metrics)
 print(name,{k:round(v['program']['ba'],4)for k,v in metrics.items()},flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:evaluate(name)
