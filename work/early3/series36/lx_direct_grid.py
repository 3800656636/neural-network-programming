from lx_duel import load_reader
from lx_env import *
from lx_write import opposite
# Train only on pseudopairs defined by the frozen white reader, with the same scene context.
class Compiler(nn.Module):
 def __init__(self,mu,scale,text):
  super().__init__();self.register_buffer('mu',mu);self.register_buffer('scale',scale);self.register_buffer('text',text)
  self.stem=nn.Sequential(nn.Linear(360,96),nn.SiLU(),nn.Linear(96,96))
  self.language=nn.Linear(200,96)
  self.head=nn.Sequential(nn.Linear(96*3,160),nn.SiLU(),nn.Linear(160,160),nn.SiLU(),nn.Linear(160,120))
 def forward(self,v,i):
  h=self.stem(((v-self.mu)/self.scale).transpose(1,2).flatten(2))
  world=h.mean(1,keepdim=True).expand_as(h)
  return self.head(torch.cat([h,world,self.language(self.text[i])[:,None,:].expand_as(h)],2))*self.scale[-1]
def fit(net):
 rd=load_reader(1)
 src=rd(T(np.load(o/'graph1.npz')['hist']).view(256,16,-1))[0].argmax(1)
 vs=[];zs=[];us=[];ps=[]
 for k in range(256,512,8):
  z,a,(p,v)=getrows(net,parts(k),1)
  vs.append(v[:,::2].half());zs.append(z[::16,-1].view(8,64,24));us.append(net.act(a)[:,-1]);ps.append(p.view(-1,64,24))
 v=torch.cat(vs);w=torch.cat(zs);u=torch.cat(us);p=torch.cat(ps)
 del vs,zs,us,ps
 mu=v.float().mean(0);scale=v.float().std(0).clamp_min(.01)
 torch.manual_seed(60812);m=Compiler(mu,scale,T(np.load(o/'vocab.npz')['vectors'][:21])*10).cuda()
 def loss(i):
  row=i//(16*21);cmd=i%21
  a=i//21;b=row*16+src[row,cmd]
  x=v[a].float();dx=m(x,cmd)
  delta=v[b,-1].float()-x[:,-1]
  out=response(net,w[row],u[a],x[:,-1]+dx)
  return (dx-delta).square().mean()+.25*(out-p[b]).square().mean()
 graphlearn(m,loss,2450,64,256*16*21,60812,.002,.001,cb=lambda j,l:print(j,float(l),flush=True),checkpoints=(100,1000,2450))
 torch.save(m.state_dict(),o/'compiler_grid.pt')
@torch.inference_mode()
def test(net,tgt):
 d=torch.load(o/'compiler_grid.pt',weights_only=True)
 m=Compiler(d['mu'],d['scale'],d['text']).cuda();m.load_state_dict(d);m.eval()
 bg=T(np.load(P/'data/train_bg.npy'));rows=[]
 for k in range(640,896,8):
  z,a,(p,v)=getrows(net,parts(k),1)
  cmd=torch.arange(21,device='cuda').repeat(8);r=torch.arange(8,device='cuda').repeat_interleave(21)*16
  def code(t):
   delta=torch.zeros_like(v[r]);delta[:,4]=m(v[r,::2],t)
   return delta
  def emit(delta):return run(net,z[r],a[r],delta)[0]
  dx=code(cmd);off=dx.reshape(8,21,64*120*5).mean(1).repeat_interleave(21,0).view_as(dx)
  pred=torch.stack([p[r],emit(dx),emit(code(L(opposite)[cmd])),emit(dx.roll(31,2)),emit(off)],1).view(8,21,5,-1)
  # All five predictions are now fixed. Evaluate against outcomes of commands estimated by the reader.
  src=L(np.load(o/'write1.npz')['donor'][k-640:k-632])
  target=np.load(o/'in'/f'x{k}.npz')['future'][:,1,:16].copy()
  goal=torch.cat([encode_frames(tgt,b,bg)for b in np.array_split(target,4)])
  cost=(pred[:,:,:,None]-goal[:,None,None]).square().mean(-1)
  err=cost.gather(-1,src[:,:,None,None].expand(-1,-1,5,1)).squeeze(-1)
  rows.append(dict(err=ar(err),near=ar(cost.argmin(-1)),src=ar(src)))
 np.savez(o/'direct_grid.npz',**{key:np.concatenate([r[key]for r in rows])for key in rows[0]})
if __name__=='__main__':
 _,tgt,net=load();orig=digest(net)
 if not (o/'compiler_grid.pt').exists():fit(net)
 test(net,tgt);assert digest(net)==orig


