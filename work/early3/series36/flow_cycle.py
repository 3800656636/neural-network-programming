# Conditional flow, anonymous write validation and unpaired translation. Never imports the judge or simulator.
from sensor import *
import relate as R
from cnvectors import norm,terms
from scipy.special import softmax
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import pdist,squareform
from functools import lru_cache
def lex():
 a=np.load('data/cnvectors.npz');return {str(k):v for k,v in zip(a['keys'],norm(a['x']))}
def language(label,speed=True):
 v=lex();out=[]
 for name in label:
  s=name[0];d=name[-1]
  out.append(np.concatenate([v['向'+d],v[s+'速']if speed else np.zeros(200)]))
 return np.asarray(out,'float32')
def coarse(effect):
 clusters=fcluster(linkage(norm(effect),method='complete',metric='cosine'),.05,'distance')-1
 n=len(np.unique(clusters));assert n==4 and (np.bincount(clusters)==2).all()
 return clusters
def wordgroup(words):return np.unique([w[-1]for w in words],return_inverse=True)[1]
def bijection(seq0,seq1,c,d):
 k=int(max(c)+1)
 a,b=c[seq0],d[seq1]
 return a,b,np.array(list(itertools.permutations(range(k))),int)
def exact(L,B,K):
 idx=(K[:,:,None]*len(L)+K[:,None,:]).reshape(len(K),-1)
 return B.ravel()[idx]@np.log(R.prob(L)).ravel()
def marginal(prob,K):
 A=np.empty((K.shape[1],)*2)
 for i in range(len(A)):A[i]=np.bincount(K[:,i],weights=prob,minlength=len(A))
 return A
def inherited(H,p,c,g):
 # Marginalize over permutations of the two modes within each group; retain escape probability for wrong anchors.
 log_prior=np.full(len(R.per),.1/len(R.per))
 table={tuple(pi):l for pi,l in zip(H,p)}
 valid=np.ones(len(R.per),bool)
 first=[]
 for u in np.unique(c):
  x,y=np.where(c==u)[0]
  valid&=g[R.per[:,x]]==g[R.per[:,y]];first.append(x)
 for j in np.flatnonzero(valid):
  log_prior[j]+=.9*table[tuple(g[R.per[j,first]])]/16
 assert np.isclose(log_prior.sum(),1)
 return np.log(log_prior)
class Bridge(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.lang=nn.Linear(d,96,bias=False)
  self.field=nn.Sequential(nn.Linear(72+96+1,160),nn.SiLU(),nn.Linear(160,72))
 def forward(self,X,t,E):return self.field(torch.cat([X,self.lang(E),t],1))
def condition(keys,c,g,per):
 # Order examples by word index. For the coarse direction only, attach a binary branch tag by discovery order.
 if len(per)==8:return torch.tensor(language(keys)),np.asarray(per)
 lang=[];ids=[]
 for i,j in enumerate(per):
  word=keys[np.where(c==i)[0][0]]
  for rank,v in enumerate(np.where(g==j)[0]):
   lang.append(np.concatenate([language([word],False)[0],np.eye(2)[rank]]))
   ids.append(v)
 return torch.tensor(np.array(lang),dtype=torch.float32),np.array(ids)
def flow(E,target,seed,steps=360):
 # Conditional rectified flow. Start distributions are isotropic and have no semantic information.
 torch.manual_seed(seed);gen=torch.Generator().manual_seed(4510+seed)
 net=Bridge(E.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.001)
 y=target.flatten(1)
 for i in range(steps):
  t=torch.rand(len(E)*6,1,generator=gen);start=.08*torch.randn(len(t),72,generator=gen);end=y.repeat(6,1)
  interpolate=(1-t)*start+t*end
  pred=net(interpolate,t,E.repeat(6,1))
  loss=F.mse_loss(pred,end-start)
  opt.param_groups[0]['lr']=.004*(.1+.9*math.cos(.5*math.pi*i/steps)**2)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 with torch.no_grad():
  t=torch.ones(len(y),1);x=torch.zeros_like(y)
  for j in range(16):x+=net(x,t*j/16,E)/16
  return net,x.view(-1,3,24),float(loss.detach())
@torch.inference_mode()
def program_response(net,protos,x):
 parts=[]
 for p in protos:
  y=torch.cat([net(z[:,:2],program=p[None].expand(len(z),-1,-1)) for z in x.split(1024)])
  parts.append(y)
 return torch.stack(parts)
def scored(s,setting,keys,d,net,m,mode,variant,logs,records,seedoff=0):
 # Scores depend only on the text and the anonymous predicted consequences of an actual write.
 a,b={'shared':('Chinese','motion'),'independent':('other','motion'),'uniform':('uniform','uniformMotion')}[setting]
 L=d[a][0];B=d[b][0]
 x=torch.from_numpy(np.load(f'data/seq_{s}.npz')[b])
 c=wordgroup(keys);g=coarse(m['effect'])
 if mode=='word':
  u,v,K=bijection(L,B,c,g);offset=0;size=4;prior=np.zeros(len(K));targetCount=2048
 else:
  u=L;v=B;K=R.per.astype(int);offset=2048;size=8;targetCount=6144
  prior=inherited(*records['coarse'],c,g) if variant!='restart' else np.zeros(len(K))
  if mode=='fixed':prior=np.zeros(len(K))
 # Disjoint target law samples for coarse and fine. Source conditionals are independently estimated from text.
 A=R.counts(u,size)
 start=32
 graph=R.counts(v[offset:offset+start+1],size)
 base=prior+exact(A,graph,K)
 cache={}
 target=torch.from_numpy(m['param'])
 assigned=np.arange(8)
 writer=mode!='fixed'
 slot_obs=x[offset:offset+targetCount+1]
 actual=B[offset:offset+targetCount+1]
 for step,budget in enumerate([32,128,512,2048]+([6144] if size==8 else [])):
  prob=softmax(base)
  prev=K[base.argmax()]
  proposals=[]
  for inner in range(6):
   guess=K[base.argmax()]
   key=tuple(guess)
   E,j=condition(keys,c,g,guess)
   if key not in cache:
    learned,z,ls=flow(E,target[j],seedoff+9200+s+int(size))
    output=program_response(net,z,slot_obs)
    err=(output-slot_obs[None,:,2]).square().mean(2)
    # A proposed dictionary is translated into the target's own writable space before comparing real outcomes.
    picked=j[cpu(err.argmin(0))]
    residual=cpu(err.min(0).values)
    cache[key]=(z,j,ls,picked,residual,learned)
   z,j,ls,picked,residual,learned=cache[key]
   new=g[picked]if size==4 else picked
   # Replace the old evidence, never count the same observation twice.
   post=prior+exact(A,R.counts(new[:budget+1],size),K)
   if variant=='anonymousOnly':
    # Pure within-symbol prediction error does not change under permutation of names.
    post=base.copy()
   w=softmax(post)
   same=bool((K[post.argmax()]==guess).all())
   proposals.append(guess.copy())
   M=marginal(w,K)
   score=dict(seed=s,setting=setting,variant=variant,stage=mode,step=step,transitions=budget,inner=inner,changed=int(not same),confidence=float(w.max()),anchors=int((M.max(1)>.95).sum()),collapse=int(size-len(np.unique(M.argmax(1)))),entropy=float(-(w*np.log(w+1e-300)).sum()),change=float(np.max(np.abs(prob-w))),agreement=float((picked[:budget+1]==actual[:budget+1]).mean()),rec=float(np.sqrt(residual[:budget+1].mean())),flowLoss=ls,marginal=' '.join(map(str,M.argmax(1))),before=' '.join(map(str,guess)),after=' '.join(map(str,K[post.argmax()])))
   logs.append(score)
   base=post;prob=w
   if same:break
  if mode=='word':
   records['coarse']=(K,prob)
  if step==0:records[mode+'_initial']=proposals[0]
  records[mode+str(budget)]=K[base.argmax()].copy()
  records[mode+str(budget)+'_matrix']=M
  if not same:print('cycle-limit',s,setting,variant,mode,budget,logs[-1],flush=True)
 if mode=='hybrid':
  records['code']=z.numpy();records['key']=j;records['order']=keys
  if variant=='main' and setting=='shared':
   torch.save(learned.state_dict(),f'models/cfm_{s}.pt')
 return base
def run():
 for s in seeds:
  net=get(s);m=np.load(f'raw/motif_{s}.npz');keys,d=R.read_side(s)
  for setting,variant in [('shared','main'),('independent','main'),('uniform','main'),('shared','restart'),('shared','anonymousOnly')]:
   stem=f'{s}_{setting}_{variant}'
   if Path(f'raw/cycle_{stem}.npz').exists():continue
   logs=[];rec={}
   for stage in ['word','hybrid']:
    scored(s,setting,keys,d,net,m,stage,variant,logs,rec)
   rec.pop('coarse')
   dump(f'raw/cycle_{stem}.csv',logs)
   atomicnp(f'raw/cycle_{stem}.npz',**rec)
   print(stem,len(logs),logs[-1]['agreement'],logs[-1]['anchors'],logs[-1]['rec'],flush=True)
if __name__=='__main__':run()

