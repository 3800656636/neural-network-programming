from ftx_collect import *
def apply(x,m):return x@m
def program(comp,v,j):
 ix,val=comp(v,L([j]*len(v)))
 return torch.zeros_like(v).flatten(1,2).scatter_(1,ix[:,:,None].expand_as(val),val).view_as(v)
def modules():
 net=load()[-1]
 reader=torch.jit.load('../program26/PushT_Translator26.pt',map_location='cuda').eval()
 comp=torch.jit.load('../program27/PushT_Compiler27.pt',map_location='cuda').eval()
 d={k:T(v)for k,v in np.load(out/'flow.npz').items()}
 return net,reader,comp,d
@torch.inference_mode()
def main():
 net,reader,comp,d=modules();orig=digest(net)
 mx,my=d['mx'],d['my'];f,b=d['forward'],d['back']
 codes=np.load(root/'sealed.npz')['auto'][0,[0,2]]-1
 assert np.array_equal(codes,[2,1])
 rec=[];t=time.time()
 for k in range(0,216,8):
  ds=np.load(out/f'd{k}.npz')
  z=T(ds['z'][1]).repeat_interleave(8,0);a=T(ds['a']);y=T(ds['y'][1])
  base=T(ds['pred'][1]);v=T(ds['v'][1])
  if k==24:
   pp,q=run(net,z,a);torch.testing.assert_close(q,v);torch.testing.assert_close(pp,base)
  ref=mx+apply(v-my,b)
  neg=mx+apply(v-my,d['backsh'])
  shift=mx+(v-my)
  aff={name:reader(r)for name,r in [('grid',v),('back',ref),('shift',shift),('scrambled',neg)]}
  # Control field is pushed forward by F(x + dx) - F(x) = dx @ f.
  dscores=[];mag=[];loc=[]
  for j in codes:
   dx=program(comp,ref,int(j));flow=apply(dx,f)
   raw=program(comp,v,int(j));shuffled=apply(program(comp,neg,int(j)),d['shuf'])
   variants=dict(null=None,raw=raw,flow=flow,wrongword=apply(program(comp,ref,int(3-j)),f),wrongsite=flow.roll(31,2),shuffled=shuffled,center=program(comp,shift,int(j)),unmapped=dx)
   preds=torch.stack([base if h is None else run(net,z,a,h)[0] for h in variants.values()],1).reshape(8,8,len(variants),-1)
   if k<24:cost=(preds-y[:,:,None]).square().mean(-1)
   else:cost=(preds[:,None]-y[:,:,None,None]).square().mean(-1)
   dscores.append(cost)
   mag.append(torch.stack([torch.linalg.vector_norm(u.flatten(1),dim=1)for u in [raw,dx,flow]],1))
   loc.append(flow.flatten(1,2).norm(dim=-1).topk(12,1).indices)
  cost=torch.stack(dscores,1)
  assert torch.isfinite(cost).all()
  np.savez_compressed(out/f'e{k}.npz',cost=ar(cost),names=list(variants),read=ar(torch.stack(list(aff.values()),1)).reshape(8,8,len(aff),-1),magnitude=ar(torch.stack(mag,1)),addr=ar(torch.stack(loc,1)))
  if k%48==0:print(k,round(time.time()-t,1),flush=True)
 assert orig==digest(net)
 (out/'frozen.json').write_text(json.dumps(dict(before=orig,after=digest(net),device=torch.cuda.get_device_name())),encoding='utf8')
if __name__=='__main__':main()
