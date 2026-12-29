"""Diagnostic only. Use paired white source raw native tensor from the identical initial state.
No paired test data are input to the independent unpaired transfer runs."""
from ftx_run import *
from ftx_feedback import gen
@torch.inference_mode()
def main():
 net,reader,comp,d=modules();orig=digest(net)
 offset=T(np.load(out/'feedback.npz')['offset'])
 f=d['forward'];b=d['back']
 for k in range(24,216,8):
  ds=np.load(out/f'd{k}.npz')
  z=T(ds['z'][1]).repeat_interleave(8,0);a=T(ds['a']);y=T(ds['y'][1])
  base=T(ds['pred'][1]);v=T(ds['v'][1]);old=T(ds['v'][0])
  ref=d['mx']+(v-d['my'])@b
  w=z[:,-1].reshape(-1,64,24);u=net.act(a)[:,-1]
  sets=[];diag=[]
  def pred(dx):
   p,h=run(net,z,a,dx)
   return p,gen(net,w,u,h[:,-1]+offset).flatten(1)
  for j in (2,1):
   ideal=program(comp,old,j)
   mapped=program(comp,ref,j)
   unadapted=program(comp,v,j)
   p,l=pred(ideal);q,h=pred(ideal@f)
   l2,h2=pred(program(comp,old,3-j)@f)
   vals=torch.stack([base,p,q,l,h,l2,h2],1).view(8,8,7,-1)
   cost=(vals[:,None]-y[:,:,None,None]).square().mean(-1)
   assert torch.isfinite(cost).all()
   sets.append(ar(cost))
   rr=[]
   for dx in [unadapted,mapped]:
    n1=(dx.square().sum(-1)>0);n2=(ideal.square().sum(-1)>0)
    overlap=(n1&n2).sum((1,2))/12
    cos=torch.nn.functional.cosine_similarity(dx.flatten(1),ideal.flatten(1))
    rr.append(ar(torch.stack([overlap,cos],1)))
   diag.append(np.stack(rr,1))
  np.savez_compressed(out/f'c{k}.npz',cost=np.stack(sets,1),names=['null','literal','transport','literal_cal','transport_cal','wrong','wrong_cal'],diag=np.stack(diag,1))
 assert orig==digest(net)
 print('done')
if __name__=='__main__':main()
