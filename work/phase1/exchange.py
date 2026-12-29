"""Exploratory within-context transplant. Action interventions without simulator labels.
Only the donated native proposals change. Recipient context, observations, direct action fixed."""
from tree import *
NODES=['1','3','4','5','2','2.4','2.4.1','2.4.2','2.4.3','2.4.1.1','2.4.1.2','2.4.1.3']
@torch.inference_mode()
def run():
 m=frozen();D=gettree(m);X,A,I=make(['combo'],range(50));names=paths()
 shifts=53;torch.manual_seed(995)
 sel=np.load(root/'cuts.npz')['ix']
 # sample 6 windows/episode for the same 50 held-out episodes
 result={};detail={}
 actual=np.load(root/"combo.npz")["leaf"]
 for op in ['scale','reverse','grip']:
  rows=[]
  for ii in np.array_split(sel,20):
   x=X[ii,:3];a=A[ii];z=a.clone()
   if op=='scale':z[:,-1,:,:3]*=.25
   elif op=='reverse':z[:,-1,:,:3]*=-1
   else:z[:,-1,:,6]*=-1
   p,v,*_=m(x,a);q,w,*_=m(x,z);L=assign(v,D)
   assert (L.cpu().numpy()==actual[ii]).mean()>.995
   p=p[:,-1];q=q[:,-1]
   def ms(y):return (y-q).square().mean((1,2))
   vals=[ms(p)]
   for node in NODES:
    depth=node.count('.')
    g=names.index(node)-sum(K[:depth])
    active=L//(K[-1]//K[depth])==g
    par=(L//(K[-1]//K[depth-1])==(g//BRANCH[depth])) if depth else torch.ones_like(active)
    masks=[active,active.roll(shifts,2),active.roll(-shifts,2)]
    for repeat in range(2):
     # Shuffle membership within the parent cluster, preserving size in each round.
     score=torch.rand(L.shape,device='cuda').masked_fill(~par,2.)
     ctrl=score.argsort(-1).argsort(-1)<active.sum(-1,keepdim=True)
     assert torch.equal(ctrl.sum(-1),active.sum(-1)) and not (ctrl & ~par).any()
     masks.append(ctrl)
    for mask in masks:

     r=m(x,a,lambda k,h:torch.where(mask[:,k,:,None],w[:,k],h))[0][:,-1]
     vals.append(ms(r))
   rows.append(torch.stack(vals,1).cpu().numpy())
  values=np.concatenate(rows)
  detail[op]=values
  den=values[:,0].sum()
  base=values[:,0].reshape(50,-1).sum(1)
  assert den>1e-12
  gain=1.-values[:,1:].reshape(len(sel),len(NODES),5).sum(0)/den
  res=[]
  for j,name in enumerate(NODES):
   arr=values[:,1+j*5:6+j*5].reshape(50,-1,5).sum(1)
   diff=arr[:,3:].mean(1)-arr[:,0]
   idx=np.random.default_rng(963).integers(0,50,size=(3000,50))
   ci=np.quantile(diff[idx].sum(1)/base[idx].sum(1),[.025,.975])
   res.append(dict(node=name,gain=float(gain[j,0]),shift=float(gain[j,1:3].mean()),parent=float(gain[j,3:].mean()),delta=float(diff.sum()/den),ci=ci.tolist(),better=int((diff>0).sum())))
  print(op,den,[(r['node'],round(r['gain']*100,2),round(r['parent']*100,2),r['better']) for r in res],flush=True)
  result[op]=res
 assert digest(m)==D['sha']
 (root/'exchange.json').write_text(json.dumps(result,indent=2))
 np.savez_compressed(root/'exchange.npz',ix=sel,paths=NODES,**detail)
if __name__=='__main__':run()

