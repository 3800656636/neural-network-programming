from sensor import *
from teach_sensor import parse
from alone_build import update
torch.set_num_threads(1)
class Device(nn.Module):
 # The unchanged gate and output recompute the final state from actual proposed writes.
 def __init__(self,m):
  super().__init__();self.gate=m.gate;self.out=m.out
 def forward(self,p):
  h=torch.zeros_like(p[:,0])
  for j in range(3):
   c=p[:,j];h=h+(c-h)*self.gate(torch.cat([c,h],1)).sigmoid()
  return self.out(h)
@torch.inference_mode()
def snapshot(s,m,prefix='private'):
 # Pre-command model histories. No language, teacher program, or physical table loaded in this stage.
 a=torch.from_numpy(np.load(f'data/{prefix}_camera_{s}.npz')['clip'])
 imgs=a.flatten(0,1)
 imgs,back=torch.unique(imgs,dim=0,return_inverse=True)
 full=[];orig=[]
 for item in imgs.split(1024):
  y,p,_=m(item,True)
  full.append(p);orig.append(y)
 p=torch.cat(full)
 interp=Device(m)
 y=interp(p)
 torch.testing.assert_close(torch.cat(orig),imgs[:,1]+y,atol=1.e-5,rtol=1.e-5)
 # Only the proposal bank and last visible frame survive. The history is not saved here.
 atomicnp(f'models/{prefix}_state_{s}.npz',last=a[:,:,1],p=p[back].reshape(len(a),2,3,24))
 code=torch.jit.trace(interp,p[:64],check_trace=False)
 torch.testing.assert_close(code(p[:129]),y[:129])
 code.save(f'models/{prefix}_exec_{s}.pt')
def nearest(p,c):
 return torch.cat([torch.cdist(part,c).argmin(1) for part in p.split(1024)])
@torch.inference_mode()
def compile_all(s,m):
 text=np.load(f'data/private_text_{s}.npz')
 keys=np.load(f'models/teach_{s}.npz')['keys']
 data=np.load(f'models/closed_program_{s}.npz')
 read=torch.tensor(data['key']);write=torch.tensor(data['bank'])
 n=len(text['groups'])
 guard=np.stack([np.isin(keys,group)for group in text['groups']])
 teacher={k:parse(text[k].reshape(n*2,8),keys).reshape(n,2,8) for k in ['correct','wrong']}
 assert guard.sum()==n*4
 batch=np.load(f'data/private_train_{s}.npz')
 x=torch.from_numpy(batch['camera'])
 future=torch.from_numpy(batch['future'])
 p=torch.cat([m(part,True)[1]for part in x.flatten(0,1).split(1024)])
 a,b=nearest(p.flatten(1),read.flatten(1)).reshape(-1,2).numpy().T
 r=np.repeat(np.arange(n),len(x)//n)
 branch=guard[r,a].astype(int)
 # Compare eight actual writes with the newly observed third frame.
 errors=[]
 for code in write:
  pred=torch.cat([m(t,program=code.expand(len(t),-1,-1)) for t in x[:,0].split(1024)])
  errors.append((pred-future).square().mean(1))
 choice=torch.stack(errors,1).argmin(1).numpy()
 atomicnp(f'raw/private_feedback_{s}.npz',branch=branch,source=b,choice=choice)
 payload=dict(guard=guard,key=read,write=write,raw=data['raw'],foreign=data['foreign'])
 # Same observations in each prefix. Counterfactual record of individual branch counts.
 for kind in ['wrong','none','correct']:
  for budget in [0,4,8,16,32,64,128]:
   if kind=='correct' and budget not in (0,128):continue
   cnt=np.zeros((n,2,8,8))
   if kind!='none':
    for lab in (0,1):cnt[np.arange(n)[:,None],lab,np.arange(8)[None],teacher[kind][:,lab]]+=.75
   mask=np.arange(len(x))%128<budget
   np.add.at(cnt,(r[mask],branch[mask],b[mask],choice[mask]),1)
   cnt+=np.random.default_rng(17435+s).uniform(0,1e-6,size=cnt.shape)
   from scipy.optimize import linear_sum_assignment
   payload[f'{kind}_{budget}']=np.stack([linear_sum_assignment(-z)[1]for z in cnt.reshape(-1,8,8)]).reshape(n,2,8)
   if kind in ('wrong','none')and budget in [16,32,64,128]:payload[f'{kind}Free_{budget}']=cnt.argmax(3)
 atomicnp(f'models/private_codes_{s}.npz',**payload)
def main():
 for s in seeds:
  net=get(s);a=digest(net);snapshot(s,net)
  assert digest(net)==a
  print('snapshot',s,a,flush=True)
 for s in seeds:
  net=get(s);a=digest(net);compile_all(s,net)
  assert digest(net)==a
  print('issue',s,a,flush=True)
if __name__=='__main__':main()
