from base36 import *
import synth
torch.set_num_threads(2)
# Autoregressive set-conditioned compiler. Two demo-set attention blocks and a GRU token decoder.
class Layer(nn.Module):
 def __init__(self,h):
  super().__init__();self.norm=nn.LayerNorm(h);self.att=nn.Linear(h,3*h);self.o=nn.Linear(h,h)
  self.mix=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,h))
 def forward(self,x):
  n,m,h=x.shape;q,k,v=self.att(self.norm(x)).view(n,m,3,4,h//4).permute(2,0,3,1,4).unbind(0)
  x=x+self.o(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,m,h))
  return x+self.mix(x)
def features(mode):
 q=torch.arange(96)
 if mode=='qwen' or mode=='shuffled':
  x=torch.from_numpy(np.load('data/qpairs.npy')).float().reshape(96*96,-1)
  if mode=='shuffled':x=x[torch.randperm(len(x),generator=torch.Generator().manual_seed(6104))]
  # Standardize unlabelled text examples only, externally trained encoder stays frozen.
  return ((x-x.mean(0))/x.std(0).clamp_min(1.e-6)).reshape(96,96,-1)
 if mode=='random':
  return torch.randn(96,96,896,generator=torch.Generator().manual_seed(1617))
 a,b=torch.meshgrid(q,q,indexing='ij')
 hot=lambda z,n:F.one_hot(z.long(),n).float()
 pos=lambda a:torch.cat([hot(a//4,24),hot(a%4,4),(a//4)[:,:,None].float()/23],-1)
 return torch.cat([pos(a),pos(b)],-1)
class Programmer(nn.Module):
 def __init__(self,features,h=80):
  super().__init__();self.register_buffer('feat',features,persistent=False)
  self.mix=nn.Sequential(nn.Linear(features.shape[-1],h),nn.GELU(),Layer(h),Layer(h),nn.LayerNorm(h))
  self.emb=nn.Embedding(17,h)
  self.gru=nn.GRU(2*h,h,batch_first=True)
  self.init=nn.Linear(h,h);self.out=nn.Linear(h,16)
 def encode(self,x,y):return self.mix(self.feat[x,y]).mean(1)
 def forward(self,x,y,c):
  ctx=self.encode(x,y);s=self.init(ctx)[None]
  inp=torch.cat([self.emb(F.pad(c[:,:-1],(1,0),value=16)),ctx[:,None].expand(-1,4,-1)],2)
  return self.out(self.gru(inp,s)[0])
 @torch.inference_mode()
 def propose(self,x,y,K=64):
  context=self.encode(x,y)
  N,h=context.shape
  hidden=self.init(context)[:,None];pred=x.new_empty((N,1,0));value=context.new_zeros((N,1))
  ids=torch.arange(N,device=x.device)[:,None];prev=x.new_full((N,1),16)
  for t in range(4):
   n=prev.shape[1];z=torch.cat([self.emb(prev),context[:,None].expand(-1,n,-1)],2)
   a,s=self.gru(z.reshape(-1,1,2*h),hidden.reshape(1,-1,h))
   log=self.out(a.view(N,n,h)).log_softmax(-1)+value[:,:,None]
   value,idx=log.flatten(1).topk(min(K,n*16),1)
   parent=idx//16;prev=idx%16
   pred=torch.cat([pred[ids,parent],prev[:,:,None]],2)
   hidden=s.view(N,n,h)[ids,parent]
  return pred
def train(mode,seed,device='cpu',steps=3000):
 path=Path(f'models/f3_{mode}_{seed}.pt')
 torch.manual_seed(seed+7263);net=Programmer(features(mode))
 if path.exists():net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));return net.eval()
 net.to(device)
 split=np.load('data/synthesis.npz');n=int((split['split']==0).sum())
 result=torch.as_tensor(split['result'][:n],device=device).long()
 code=torch.as_tensor(split['code'][:n],device=device).long()
 bs=96;lr=.002
 # Separate randomness for the demonstration subsets and minibatches.
 g=torch.Generator(device=device).manual_seed(8077+seed)
 # 16 permutations of training states per mapping, uniform selection of one block.
 demos=torch.rand(n,96,device=device,generator=g).argsort(1).reshape(n,12,8)
 table=result[:,None].expand(-1,12,-1).gather(2,demos)
 demos=demos.flatten(0,1);answers=table.flatten(0,1)
 def loss(idx):
  target=code[idx//12]
  return F.cross_entropy(net(demos[idx],answers[idx],target).view(-1,16),target.flatten())
 start=time.time();log=[]
 if device=='cpu':
  opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001,betas=(.9,.985))
  order=torch.randint(len(demos),(steps,bs),generator=g)
  for j,idx in enumerate(order):
   opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=lr*min(.2+.8*j/60,1)*(.1+.9*math.cos(j*math.pi*.5/steps)**2)
   l=loss(idx);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
   if j%500==499:log.append((j+1,float(l.detach())));print(mode,seed,log[-1],flush=True)
 else:
  graphlearn(net,loss,steps,bs,len(demos),55000+seed,lr=lr,cb=lambda j,l:log.append((j,float(l))),checkpoints=range(500,steps+1,500))
 torch.save(net.cpu().state_dict(),path)
 jdump(f'raw/F3net_{mode}_{seed}.json',dict(elapsed=time.time()-start,log=log,mode=mode,device=device,params=npar(net),seed=seed,steps=steps,batch=bs,n=n))
 return net.eval()
def run(modes,device='cpu'):
 cat=np.load('data/frozen_library.npz')
 x,y,gt,truth=synth.case();n=len(x)
 for mode in modes:
  rows=[]
  for j,seed in enumerate(synth.S):
   T=cat['machines'][j];net=train(mode,seed,device)
   r=np.random.default_rng(967451+seed)
   p=net.propose(torch.tensor(x).long(),torch.tensor(y).long()).numpy().astype('uint8')
   # Four groups of proposals conditioned on execution feedback versus fixed beam search.
   for name,c in [('beam',p),('refine',synth.evolve(T,x,y,r,p))]:
    rows.append(synth.report(T,x,y,gt,truth,c,seed,mode+'_'+name))
  dump(f'summary/F3_{mode}.csv',rows)
if __name__=='__main__':run(sys.argv[2:],sys.argv[1])
