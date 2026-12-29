from lx_direct import *
def compiler(s=0):
 d=torch.load(o/('compiler_grid.pt'if s else 'compiler.pt'),weights_only=True)
 m=Compiler(d['mu'],d['scale'],d['text']).cuda();m.load_state_dict(d);return m.eval()
@torch.inference_mode()
def issue(net,m,z,a,v,cmd):
 # Takes identical receiver context for all words. No target, donor, controller or labels.
 delta=torch.zeros_like(v);delta[:,4]=m(v[:,::2],cmd)
 return run(net,z,a,delta)[0]
@torch.inference_mode()
def command(net,m,z,a,text):
 idx=np.load(o/'vocab.npz')['names'][:21].tolist().index(text)
 p,v=run(net,z,a);query=L([idx]*len(z))
 goal=issue(net,m,z[::16],a[::16],v[::16],query[::16])
 return (p.view(-1,16,1536)-goal[:,None]).square().mean(-1).argmin(1)
@torch.inference_mode()
def main():
 _,_,net=load();orig=digest(net)
 for s in [0,1]:
  m=compiler(s);rows=[]
  for k in range(640,896,8):
   z,a,(p,v)=getrows(net,parts(k),s)
   row=torch.arange(8,device='cuda').repeat_interleave(21)*16;cmd=torch.arange(21,device='cuda').repeat(8)
   goal=issue(net,m,z[row],a[row],v[row],cmd).view(8,21,-1)
   mean=goal.mean(1,keepdim=True)
   delta=torch.zeros_like(v[row]);delta[:,4]=m(v[row,::2],cmd).roll(31,1)
   bad=run(net,z[row],a[row],delta)[0].view(8,21,-1)
   def select(y):return (p.view(8,1,16,-1)-y[:,:,None]).square().mean(-1).argmin(-1)
   j=select(goal)
   if k==640:assert torch.equal(j[:,7],command(net,m,z,a,'保持接触'))
   rows.append(dict(action=ar(j),wrong=ar(j[:,opposite]),mean=ar(select(mean).expand_as(j)),slot=ar(select(bad))))
  np.savez(o/f'exec{s}.npz',**{t:np.concatenate([r[t] for r in rows])for t in rows[0]})
 assert orig==digest(net)
if __name__=='__main__':main()

