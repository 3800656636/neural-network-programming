from lx_execute import *
import lx_duel as ld
from lx_tree import index
@torch.inference_mode()
def main():
 enc,tgt,net=load();orig=digest(net);bg=T(np.load(P/'data/train_bg.npy'));stats=json.load(open(P/'run/split.json'));am,sd=T(stats['train_mean']),T(stats['train_std'])
 init=torch.load(o/'control.pt',weights_only=True);ld.mu=init['mean'];bias=init['model']['bias']
 fm=Field().cuda();fm.load_state_dict(init['model']);fm.eval()
 C=T(bank['original128']);c=T(bank['centers']);g=L(bank['parents'])
 tree=dict(np.load(o/'tree1.npz'));n=len(tree['root']);rd=load_reader(1)
 models={};comp=[compiler(s)for s in [0,1]];dest=o/'fresh'
 for mode in ['none','old7','all']:
  for seed in [501,502,503]:
   m=ld.make();m.load_state_dict(torch.load(o/f'{mode}{seed}.pt',weights_only=True));models[mode,seed]=m.eval()
 rows=[]
 for k in range(1000,1256,8):
  d=np.load(dest/f'b{k}.npz');a=((T(d['a'])-am)/sd).reshape(-1,4,6)
  cmds=[];white=None
  for s in [0,1]:
   z=encode_frames(enc,d['past'][:,s].copy(),bg).repeat_interleave(16,0)
   y=encode_frames(tgt,d['goal'][:,s,None].copy(),bg)[:,0]
   p,v=run(net,z,a)
   row=torch.arange(8,device='cuda').repeat_interleave(21)*16;cmd=torch.arange(21,device='cuda').repeat(8)
   goal=issue(net,comp[s],z[row],a[row],v[row],cmd).view(8,21,-1)
   cmds.append(ar((p.view(8,1,16,-1)-goal[:,:,None]).square().mean(-1).argmin(-1)))
   if s==0:white=(p.view(8,16,-1)-y[:,None]).square().mean(-1)
  pa,loc=nodes(v,C,c,g);ix=index(ar(v.half()),ar(torch.where(loc>=0,loc+128,pa)),tree)
  h=np.zeros((len(v),n+1),'f');np.add.at(h,(np.arange(len(v))[:,None],ix.reshape(len(v),-1)),1)
  signals=rd(T(h[:,:n]).view(8,16,n))[0]
  x=ld.calc(v,16);g4=init['lookup'][L(ix[:,4])]
  variants=dict(base=0,env4=bias+fm(torch.cat([x,g4],-1)),env0=bias+fm(torch.cat([x,0*g4],-1)))
  for mode in ['none','old7','all']:
   dx=[models[mode,seed](torch.cat([x,ld.inject(signals,mode)],-1))for seed in [501,502,503]]
   variants[mode]=bias+torch.stack(dx).mean(0)
  costs=[white]
  for name,q in variants.items():
   delta=torch.zeros_like(v);delta[:,4]=q
   pred=run(net,z,a,delta)[0].view(8,16,-1)
   costs.append((pred-y[:,None]).square().mean(-1))
  rows.append(dict(cost=ar(torch.stack(costs,1)),cmd=np.stack(cmds,1),a=d['a'][:,:,-1]))
  if k%64==40:print(k,flush=True)
 assert orig==digest(net)
 np.savez(o/'fresh.npz',keys=['white',*variants.keys()],**{t:np.concatenate([r[t]for r in rows])for t in rows[0]})
if __name__=='__main__':main()

