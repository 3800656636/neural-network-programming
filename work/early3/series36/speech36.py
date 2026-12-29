from base36 import *
from scipy.cluster.vq import kmeans2
import relate as R
torch.set_num_threads(1)
class AudioMachine(nn.Module):
 def __init__(self):
  super().__init__()
  def stage(a,b):
   return nn.Sequential(nn.Conv1d(a,b,5,padding=2),nn.BatchNorm1d(b),nn.GELU(),nn.MaxPool1d(2))
  self.net=nn.Sequential(stage(40,64),stage(64,80),stage(80,96),nn.AdaptiveAvgPool1d(3),nn.Flatten(),nn.Dropout(.15),nn.Linear(288,64),nn.LayerNorm(64))
  self.gen=nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,48),nn.LayerNorm(48))
  self.gate=nn.Linear(112,48)
  self.query=nn.Linear(48,64)
  self.read=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,10))
 def internal(self,z,write=None):
  h=z.new_zeros((len(z),48));ps=[]
  for j in range(3):
   p=self.gen(torch.cat([z,self.query(h)],1));ps.append(p)
   if write is not None:p=write[:,j]
   h=h+self.gate(torch.cat([z,h],1)).sigmoid()*(p-h)
  return self.read(h),torch.stack(ps,1)
 def forward(self,x):return self.internal(self.net(x))[0]
def train(fold,x,y,speaker):
 fn=Path(f'models/speech_{fold}.pt')
 torch.manual_seed(8840+fold)
 model=AudioMachine()
 if not fn.exists():
  ix=torch.where(speaker!=fold)[0];g=torch.Generator().manual_seed(59501+fold)
  t=time.time()
  it=900;opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.004)
  for j,idx in enumerate(ix[torch.randint(len(ix),(it,64),generator=g)]):
   w=x[idx].clone();n=len(idx)
   # Spec masking using training samples only.
   i=torch.randint(37,(n,1),generator=g);v=torch.randint(44,(n,1),generator=g)
   w[torch.arange(n)[:,None],i+torch.arange(4)]=0
   w.transpose(1,2)[torch.arange(n)[:,None],v+torch.arange(5)]=0
   opt.param_groups[0]['lr']=.0025*(.06+.94*math.cos(math.pi*.5*j/it)**2)
   pred=model(w);loss=F.cross_entropy(pred,y[idx])
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  torch.save(model.state_dict(),fn);print('fit',fold,npar(model),time.time()-t,float(loss.detach()),flush=True)
 else:model.load_state_dict(torch.load(fn,weights_only=True,map_location='cpu'))
 return model.eval().requires_grad_(False)
def data():
 d=np.load('data/speech.npz');x=torch.from_numpy(d['mel']);y=torch.from_numpy(d['target']).long();sp=torch.from_numpy(d['speaker']).long()
 return x,y,sp
@torch.no_grad()
def infer(model,x):
 z=torch.cat([model.net(v)for v in x.split(128)])
 out,p=model.internal(z)
 return z,out,p
def centers(x,k,s):
 best=1e20
 for j in range(12):
  a,b=kmeans2(x,k,iter=32,minit='++',seed=s+2201*j)
  val=((a[b]-x)**2).sum()
  if val<best:best=val;ans=(a,b)
 return ans
@torch.inference_mode()
def assess(fold,model,x,y,sp):
 z,logits,p=infer(model,x)
 tr=sp!=fold;te=~tr
 # Unsupervised features from all three generated proposals at every time. Retain the firing trajectory for translation.
 v=p[tr].reshape(-1,48).numpy();c,ids=centers(v,10,11030+fold)
 at=torch.cdist(p.reshape(-1,48),torch.from_numpy(c)).argmin(1).reshape(-1,3)
 # Cluster only the internally generated ordered proposition tuples, never waveform features.
 q=F.normalize(p.flatten(1),dim=1);a,_=centers(q[tr].numpy(),10,18301+fold)
 assign=torch.cdist(q,torch.from_numpy(a)).argmin(1)
 proto=torch.stack([p[(assign==k)&tr].mean(0)for k in range(10)])
 program=torch.stack([p[(y==k)&tr].mean(0)for k in range(10)])
 # Candidate role names inferred by writing each prototype across 64 validation contexts from training speakers.
 z0=z[tr][:64]
 probe=torch.stack([model.internal(z0,rep[None].expand(len(z0),3,48))[0].softmax(1).mean(0)for rep in proto])
 names=probe.argmax(1);user=names[assign[te]];yy=y[te];orig=logits[te].argmax(1)
 # All pairs, every utterance. Digit labels appear only in the explicitly guided and oracle branches.
 wrong=orig.clone();goal=(yy+1)%10
 address=probe.argmax(0)
 ref=names[assign]
 result=[]
 for mode in ['native','post','guided','probe','blind_cluster','wrong','oracle','off','undo']:
  if mode=='native':ans=orig
  elif mode=='post':ans=(orig+1)%10
  elif mode=='undo':ans=model.internal(z[te])[0].argmax(1)
  else:
   W=program[(orig+1)%10]
   if mode=='probe':W=proto[address[(orig+1)%10]]
   if mode=='blind_cluster':W=proto[address[(user+1)%10]]
   if mode=='wrong':W=proto[address[(user+3)%10]]
   if mode=='oracle':W=program[goal]
   if mode=='off':W=torch.zeros_like(p[te])
   ans=model.internal(z[te],W)[0].argmax(1)
  result.append(dict(fold=fold,n=int(te.sum()),mode=mode,params=npar(model),named=len(names.unique()),clusterRead=float((user==yy).float().mean()),base=float((orig==yy).float().mean()),new=float((ans==goal).float().mean()),restore=float((ans==orig).float().mean())))
 # Localized policy. Keep 8 classes unchanged.
 targeted=(yy==2)|(yy==7)
 choose=(user==2)|(user==7)
 alternative=torch.where(choose,9-user,user)
 written=model.internal(z[te],proto[address[alternative]])[0].argmax(1)
 changed=torch.where(choose,written,orig)
 oldright=(yy==orig)&~targeted
 metrics=dict(fold=fold,base=float((yy==orig).float().mean()),target=float((changed[targeted]==9-yy[targeted]).float().mean()),side=float((changed[~targeted]==orig[~targeted]).float().mean()),oldCorrect=int(oldright.sum()),keptCorrect=float((changed[oldright]==yy[oldright]).float().mean()))
 atomicnp(f'raw/speech_{fold}.npz',input=z,logits=logits,p=p,centers=c,atoms=at,assign=assign,proto=proto,program=program,probe=probe)
 print('score',fold,metrics,'probe',result[4]['new'],flush=True)
 return result,metrics
def run():
 x,y,sp=data();results=[];edits=[]
 for fold in range(6):
  model=train(fold,x,y,sp)
  r,z=assess(fold,model,x,y,sp);results+=r;edits.append(z)
 dump('summary/H_speech_seed.csv',results);dump('summary/H_speech_edit.csv',edits)
 dump('summary/H_speech.csv',R.agg(results,['mode'],list(results[0])[4:]))
if __name__=='__main__':run()
