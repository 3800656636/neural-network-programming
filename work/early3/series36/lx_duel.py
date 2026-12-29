from lx_env import *
from lx_read import Reader
from lx_tree import index
def load_reader(s=1):
 d=torch.load(o/f'reader{s}.pt',weights_only=True)
 m=Reader(d['word'],d['coef'],d['sigma']).cuda()
 m.load_state_dict(d);return m.requires_grad_(False).eval()
def calc(v,count):
 h=v[:,4]-mu
 diff=h-h.reshape(-1,count,64,120).mean(1,keepdim=True).expand(-1,count,-1,-1).reshape_as(h)
 return torch.cat([h,diff,v[:,4]-v[:,0]],-1)
def inject(signals,mode):
 r=signals.clone()
 if mode=='old7':r[:,:,7:]=0
 if mode=='none':r.zero_()
 if mode=='dir5':r[:,:,:16]=0
 if mode=='new14':r[:,:,:7]=0
 if mode=='swap':r=r[:,:,[1,0,3,2,5,6,5,8,7,10,9,12,11,10,15,14,17,18,17,20,19]]
 if mode=='shift':r=r.roll(3,1)
 return 10*r.reshape(-1,1,21).expand(-1,64,-1)
def make():
 return nn.Sequential(nn.Linear(381,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,120)).cuda()
def train(net,rd):
 rs=[]
 for k in range(256,512,8):
  _,_,w,u,v,y=native(net,k)
  rs.append((w,u,v[:,4],calc(v,16).half(),y[:,:16].reshape(-1,64,24)))
 w,u,p,x,y=[torch.cat(a).reshape(256,16,64,-1)for a in zip(*rs)];del rs
 q=rd(T(np.load(o/'graph1.npz')['hist']).reshape(256,16,-1))[0]
 for mode in ['none','old7','all','dir5']:
  for seed in [501,502,503]:
   path=o/f'{mode}{seed}.pt'
   if path.exists():continue
   torch.manual_seed(seed);m=make()
   sig=inject(q,mode)[:,0].view(256,16,-1)
   def loss(i):
    def take(v):return v[i].flatten(0,1)
    dx=m(torch.cat([take(x).float(),take(sig)[:,None].expand(-1,64,-1)],-1))
    pred=response(net,take(w),take(u),take(p)+bias+dx).view(len(i),16,-1)
    actual=y[i].flatten(2);err=pred-actual;mm=err.mean(1,keepdim=True)
    costs=(pred.square().mean(-1)[:,None]-2*(actual@pred.transpose(1,2))/1536)
    rank=F.cross_entropy((-(costs-costs.mean(-1,keepdim=True))/.015).flatten(0,1),torch.arange(16,device='cuda').repeat(len(i)))
    return (err-mm).square().mean()+.01*mm.square().mean()+.0001*dx.square().mean()+.02*rank
   graphlearn(m,loss,1200,4,256,seed,.002,.001,cb=lambda j,l:print(mode,seed,float(l),flush=True),checkpoints=(1200,))
   torch.save(m.state_dict(),path)
@torch.inference_mode()
def test(enc,tgt,net,rd):
 bg=T(np.load(P/'data/train_bg.npy'));stats=json.load(open(P/'run/split.json'));am,sd=T(stats['train_mean']),T(stats['train_std'])
 C=T(bank['original128']);c=T(bank['centers']);g=L(bank['parents'])
 tree=dict(np.load(o/'tree1.npz'));n=len(tree['root'])
 m=Field().cuda();m.load_state_dict(init['model']);m.eval()
 models={}
 for mode in ['none','old7','all','dir5']:
  for seed in [501,502,503]:
   model=make();model.load_state_dict(torch.load(o/f'{mode}{seed}.pt',weights_only=True))
   models[mode,seed]=model.eval()
 for old in [True,False]:
  rows=[];queries=[]
  for k in (range(24,216,8)if old else range(512,896,8)):
   cnt=8 if old else 16
   if old:
    d=np.load(root/'input'/f'x{k}.npz')
    a=((T(d['a'])-am)/sd).reshape(-1,4,6)
    z=encode_frames(enc,d['past'][:,1].copy(),bg).repeat_interleave(cnt,0)
    y=encode_frames(tgt,d['goals'][:,1].copy(),bg)[:,1]
    p,v=run(net,z,a);pa,loc=nodes(v,C,c,g)
    ix=index(ar(v.half()),ar(torch.where(loc>=0,loc+128,pa)),tree)
   else:
    z,a,(p,v)=getrows(net,parts(k),1);y=T(parts(k)['y'][1,:,-1]);ix=indexes(1,k)
   h=np.zeros((len(v),n+1),'f');np.add.at(h,(np.arange(len(v))[:,None],ix.reshape(len(v),-1)),1)
   signals=rd(T(h[:,:n]).view(8,cnt,n))[0];queries.append(ar(signals))
   x=calc(v,cnt);g4=init['lookup'][L(ix[:,4])]
   vec=m(torch.cat([x,g4],-1));zero=m(torch.cat([x,0*g4],-1))
   variants=dict(base=0,static=bias,env4=bias+vec,env0=bias+zero)
   for mode in ['none','old7','all','dir5','swap','shift','zero','slot']:
    dx=[]
    for seed in [501,502,503]:
     model=models[mode if (mode,seed)in models else 'all',seed]
     r=model(torch.cat([x,inject(signals,'none' if mode=='zero' else mode)],-1))
     if mode=='slot':r=r.roll(31,1)
     dx.append(r)
     if mode in ['none','old7','all','dir5']:variants[mode+str(seed)]=bias+r
    variants[mode]=bias+torch.stack(dx).mean(0)
   costs=[]
   for name,r in variants.items():
    delta=torch.zeros_like(v);delta[:,4]=r
    pp=run(net,z,a,delta)[0].view(8,cnt,-1)
    costs.append((pp-y[:,None]).square().mean(-1))
   rows.append(ar(torch.stack(costs,1)))
   if k%80==0:print(old,k,flush=True)
  np.savez(o/f'duel{int(old)}.npz',keys=list(variants),cost=np.concatenate(rows),queries=np.concatenate(queries))
if __name__=='__main__':
 init=torch.load(o/'control.pt',weights_only=True);mu=init['mean'];bias=init['model']['bias']
 enc,tgt,net=load();orig=digest(net);rd=load_reader()
 train(net,rd);test(enc,tgt,net,rd);assert orig==digest(net)

