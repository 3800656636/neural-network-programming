# Adaptation of the native 120-dimensional contents. No codebook refit on new scenes.
from base36 import *
from pace import Pacer
sys.path.insert(0,'../program22')
from extract import load,encode_frames,T,L,ar,P
from cluster import assign
ARCH=Path('../program22');DICT=Path('../arena29')
torch.set_num_threads(1)
def stats():
 s=json.loads((P/'run/split.json').read_text())
 return T(s['train_mean']),T(s['train_std'])
def encode_a(actions):
 mu,sd=stats()
 return ((actions-mu)/sd).reshape(*actions.shape[:-2],-1,6)
def transform(a):
 # Known coordinates, ninety degrees in the simulator's signed action axes.
 mu,sd=stats();r=a.clone();v=r[:,-1].view(-1,3,2)*sd+mu
 x,y=v.unbind(-1);rot=torch.stack([-y,x],-1);r[:,-1]=((rot-mu)/sd).flatten(1)
 return r
def execute(net,z,a,t=1,patch=None):
 calls=[]
 def hook(m,inputs,out):
  j=len(calls);calls.append(out)
  if patch is not None:return patch(j,out)
 h=net.make.register_forward_hook(hook)
 try:y=net(z,a,t)
 finally:h.remove()
 assert len(calls)==5*t
 return y,torch.stack(calls,1)
def getnet():
 enc,target,net=load()
 assert sum(npar(n)for n in [enc,net])==1800784
 return enc,target,net
@torch.no_grad()
def encode_sources():
 enc,target,net=getnet()
 info=dict(modelPath=str(P/'cloud33/full.pt'),fileSHA=hashlib.sha256((P/'cloud33/full.pt').read_bytes()).hexdigest(),enc=npar(enc),net=npar(net),target=npar(target),start=digest(net))
 pace=Pacer();bg=T(np.load(P/'data/train_bg.npy'))
 for j,d in enumerate(sorted(Path('data/push').glob('?_????.npz'))):
  out=Path('data/pushZ')/d.name;out.parent.mkdir(exist_ok=True)
  if out.exists():continue
  q=np.load(d)
  z=encode_frames(enc,q['rgb'],bg)
  img=q['future'].reshape(-1,2,224,224,3)
  y=torch.cat([encode_frames(target,item,bg)for item in np.array_split(img,4)]).reshape(len(z),4,2,-1)
  a=encode_a(T(q['actions']))
  assert torch.allclose(transform(a[:,0,:4]),a[:,1,:4],atol=1.e-5)
  atomicnp(out,z=z,y=y,a=a)
  if j%8==0:print('encode',j,tuple(z.shape),tuple(y.shape),flush=True)
  pace.tick((j+1)*16)
 info['end']=digest(net);assert info['start']==info['end']
 jdump('summary/H_push_model.json',info)
def series(code):
 batches=sorted(Path('data/pushZ').glob(f'{code}_????.npz'))
 assert len(batches)==[64,16,64,64][code]
 return [T(np.concatenate([np.load(f)[k]for f in batches]))for k in ['z','a','y']]
def local(v,i,params):
 keep=np.setdiff1d(np.arange(128),params['parents'])
 arr=np.full(128,124);arr[keep]=np.arange(124);idx=L(arr)[i]
 cnt=v.new_zeros(len(i),156)
 cnt.scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.float32));cnt[:,124]=0
 batch,site=torch.where(idx==124)
 f=F.linear(v[batch,site]-T(params['mean']),T(params['w']),T(params['bias']))
 w,j=f.topk(4);w=w.relu()
 norm=w.sum(1,keepdim=True)
 r=torch.where(norm>0,w/norm.clamp_min(1.e-12),torch.full_like(w,.25))
 cnt[:,124:].index_add_(0,batch,torch.zeros_like(f).scatter_(1,j,r))
 assert torch.allclose(cnt.sum(1),torch.full((len(cnt),),320.,device=cnt.device))
 return cnt
@torch.no_grad()
def census(net):
 c=T(np.load('../program23/anonymous.npz')['centers'])
 assert np.allclose(ar(c),np.load(ARCH/'centers.npz')['c'][np.load('../program23/key.npy')])
 pc=Pacer()
 for j in [1,0]:
  z,a,y=series(j)
  sae={k:dict(np.load(DICT/f'{k}_sae.npz'))for k in ('guided','blind')}
  bank={}
  for b in range(0,len(z),24):
   sl=slice(b,b+24);u=z[sl].repeat_interleave(4,0)
   aa=a[sl].reshape(-1,5,6)
   pred,p=execute(net,u,aa[:,:4])
   if b==0:torch.testing.assert_close(pred,net(u,aa[:,:4],1),atol=1.e-6,rtol=1.e-6)
   v=p.flatten(1,2);ix=assign(v.flatten(0,1),c).view(-1,320)
   hist=v.new_zeros(len(v),128).scatter_add_(1,ix,torch.ones_like(ix,dtype=torch.float))
   inp=aa.flatten(1)
   # Values under all four actions, no target frames or physical outcomes available to these features.
   row=dict(orig=hist,summary=torch.cat([p.mean(2),p.std(2),p.amax(2)],2).flatten(1),first=p[:,0].mean(1),last=p[:,-1].mean(1),
            act=inp[:,:24],shift=pred[:,0]-u[:,-1],motion=(pred[:,0]-u[:,-1]).norm(dim=1,keepdim=True),pos=u[:,-1])
   for k,vv in sae.items():row[k]=local(v,ix,vv)
   for k,d in row.items():bank.setdefault(k,[]).append(ar(d))
   pc.tick((b//24+1)*16)
  atomicnp(f'raw/H_push_read_{j}.npz',**{k:np.concatenate(t)for k,t in bank.items()})
  print('role census',j,len(a)*4*320,flush=True)
if __name__=='__main__':
 if 'encode'in sys.argv:encode_sources()
 if 'read'in sys.argv:census(getnet()[-1])



