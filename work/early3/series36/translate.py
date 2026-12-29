# Read/write learned strings on pseudopairs. Judges remain external.
from sensor import *
from cnvectors import norm
from synthnet import Layer
import relate as R
torch.set_num_threads(1)
# In each line, the first token is canonical, the next two optionally seen in training, and the remaining forms are held out.
words=[
 ['向右','右边','右侧','右','往右'],
 ['向左','左边','左侧','左','左移'],
 ['向上','上方','上边','上','上移'],
 ['向下','下方','下边','下','下降'],
 ['慢速','低速','缓慢','慢','缓缓'],
 ['快速','高速','迅速','快','急速']]
def indices(keys):
 groups={w[-1]:i for i,w in enumerate(['右','左','上','下','慢','快'])}
 return torch.tensor([[groups[t[-1]],groups[t[0]]]for t in keys])
def embedding(variant,seed):
 a=np.load('data/cnvectors.npz');v=dict(zip(a['keys'],norm(a['x'])))
 t=torch.from_numpy(np.stack([[v[x]for x in row] for row in words]))
 if variant=='random':t=F.normalize(torch.randn(t.shape,generator=torch.Generator().manual_seed(seed+101)),dim=-1)
 if variant=='permuted':
  # Retrain with a randomly permuted dictionary; synonym membership is not preserved.
  t=t.flatten(0,1)[torch.randperm(30,generator=torch.Generator().manual_seed(seed+9910))].reshape(t.shape)
 return t
class Translator(nn.Module):
 def __init__(self,di,Ni,do,No,h=48):
  super().__init__()
  self.N=No
  self.emb=nn.Linear(di,h);self.pos=nn.Parameter(torch.randn(1,Ni,h)*.2)
  self.mix=nn.Sequential(Layer(h),Layer(h),nn.LayerNorm(h))
  self.q=nn.Parameter(torch.randn(1,No,h)*.2)
  self.att=nn.Linear(h,h);self.out=nn.Linear(h,do)
 def forward(self,x):
  y=self.mix(self.emb(x)+self.pos)
  z=F.scaled_dot_product_attention(self.q.expand(len(y),-1,-1),self.att(y),y)
  return self.out(z)
def getdata(s):
 z=np.load(f'raw/cycle_{s}_shared_main.npz');k=z['order'];map=z['key']
 anon=np.load(f'raw/motif_{s}.npz');p=np.load(f'raw/anonymous_{s}.npz')
 return k,indices(k),torch.from_numpy(p['discover_all']),torch.from_numpy(np.argsort(map)[anon['discover']]),torch.from_numpy(p['held_all']),torch.from_numpy(anon['param'][map])
def held(s,index):
 # Hold out two combinations but keep all single-word factors in the bilingual training set.
 return ((index[:,0]==s%4)&(index[:,1]==4))|((index[:,0]==(s+1)%4)&(index[:,1]==5))
def fit(s,variant='word',curr='six',numlex=1):
 k,index,p,y,x,C=getdata(s)
 hold=held(s,index);allow=torch.ones(8,dtype=torch.bool) if curr=='all'else ~hold
 train=torch.where(allow[y])[0];E=embedding(variant,s);torch.manual_seed(20040+s)
 read=Translator(24,3,200,2)
 write=Translator(200,2,24,3)
 g=torch.Generator().manual_seed(221089+s)
 opt=torch.optim.AdamW(list(read.parameters())+list(write.parameters()),lr=.003,weight_decay=.002)
 steps=520
 for j in range(steps):
  ix=train[torch.randint(len(train),(48,),generator=g)]
  lang=E[index[y[ix]],torch.randint(numlex,(len(ix),2),generator=g)]
  totext=F.normalize(read(p[ix]),dim=-1);fromtext=write(lang)
  # Apposed losses have completely disjoint parameter sets, no metric mixture.
  l1=1-(totext*lang).sum(2).mean()
  l2=F.mse_loss(fromtext,C[y[ix]])
  opt.param_groups[0]['lr']=.003*(.12+.88*math.cos(j*math.pi*.5/steps)**2)
  opt.zero_grad(set_to_none=True);(l1+l2).backward();opt.step()
  if j==steps-1:print(s,variant,curr,numlex,round(float(l1.detach()),4),round(float(l2.detach()),4),flush=True)
 read.eval().requires_grad_(False);write.eval().requires_grad_(False);net=get(s)
 stem=f'{s}_{variant}_{curr}_{numlex}'
 torch.save(dict(read=read.state_dict(),write=write.state_dict()),f'models/trans_{stem}.pt')
 results={};z=events(s,'held')[:1024,:2]
 out=F.normalize(read(x),dim=-1)
 for name,a in [('known',0),('alias',3),('alias2',4)]:
  answers=E[:,a]
  direction=(out[:,0]@answers[:4].T).argmax(1)
  speed=(out[:,1]@answers[4:].T).argmax(1)+4
  results[name+'_read']=torch.stack([direction,speed],1)
  lang=E[index,a];gen=write(lang)
  results[name+'_code']=gen
  projected=torch.cdist(gen.flatten(1),C.flatten(1)).argmin(1)
  results[name+'_projected']=projected
  for tag,c in [('direct',gen),('snap',C[projected])]:
   response=torch.stack([(net(z,program=v[None].expand(len(z),-1,-1))-z[:,1]).mean(0)for v in c])
   results[name+'_'+tag]=response
 atomicnp(f'raw/trans_{stem}.npz',ids=index,keys=k,hold=hold,**results)
def run():
 for s in seeds:
  for variant,curr,n in [('word','all',1),('random','all',1),('word','six',1),('random','six',1),('permuted','six',1),('word','six',3),('random','six',3)]:
   stem=f'{s}_{variant}_{curr}_{n}'
   if not Path(f'raw/trans_{stem}.npz').exists():fit(s,variant,curr,n)
if __name__=='__main__':run()
