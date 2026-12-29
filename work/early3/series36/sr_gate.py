"""Does the old graph/flow lexicon identify the actual causal write sites? No truth fields."""
from sr_native import *
@torch.inference_mode()
def main():
 check()
 enc,tgt,net=load();orig=digest(net)
 comp=torch.jit.load('../program27/PushT_Compiler27.pt',map_location='cuda').eval()
 bg=T(np.load(P/'data/train_bg.npy'));stats=json.load(open(P/'run/split.json'))
 mu,sd=T(stats['train_mean']),T(stats['train_std'])
 # Decode flow prototypes back into their nearest native 120d content clusters.
 flowed=T(bank['writes']);cent=T(bank['centers'])
 anchors=assign(flowed.flatten(0,1),cent).view(7,8)
 print('anchor matches',int((anchors==L(bank['candidates'])).sum()),flush=True)
 chosen=np.load(root/'sealed.npz')['auto'][0]
 assert chosen[0]>0 and chosen[2]>0
 out=[];en=[];count=[];other=[];ctrl=[];nameids=[]
 for k in range(24,216,8):
  f=np.load(root/'input'/f'x{k}.npz')
  z=encode_frames(enc,f['past'][:,0].copy(),bg).repeat_interleave(8,0)
  a=((T(f['a'])-mu)/sd).reshape(-1,4,6)
  y=encode_frames(tgt,f['goals'][:,0].copy(),bg)
  trace=np.load(root/'trace'/f'p{k}.npz')
  base,v=run(net,z,a)
  local=L(trace['local'][:,0].reshape(-1,320))
  results=[];eng=[];counts=[];non=[];controls=[];match=[]
  for dom in [0,2]:
   w=int(chosen[dom])-1
   ix,val=comp(v,L([w]*len(v)))
   assert np.array_equal(ar(ix).reshape(8,8,12),trace['address'][:,0,:,w])
   lid=local.gather(1,ix)
   major=lid>=0
   precise=torch.isin(lid,anchors[w])
   energy=val.square().sum(-1)
   eng.append(ar(torch.stack([energy,energy*major,energy*precise],-1)))
   counts.append(ar(torch.stack([major,precise],-1)))
   non.append(ar(torch.stack([(local>=0).sum(1),torch.isin(local,anchors[w]).sum(1)],-1)))
   results_j=[]
   # Paired masking: only the allowed sites versus the exact complement.
   for keep in [major,~major,precise,~precise]:
    dx=torch.zeros_like(v).flatten(1,2).scatter_(1,ix[:,:,None].expand_as(val),val*keep[:,:,None]).view_as(v)
    pred=run(net,z,a,dx)[0]
    cost=(pred.reshape(8,8,-1)-y[:,dom,None]).square().mean(-1)
    results_j.append(ar(cost))
   results.append(np.stack(results_j,1))
   # Additional direct graph -> flow read, score actions from native membership (no 27).
   score=T(np.load(root/'audit.npz')['posterior'])
   pred=[]
   for l in range(3):
    member=torch.isin(local,anchors[l])
    pred.append((member*score[l,local.clamp_min(0)]).sum(1))
   match.append(ar(torch.stack(pred,-1)).reshape(8,8,3))
  out.append(np.stack(results,1));en.append(np.stack(eng,1));count.append(np.stack(counts,1));other.append(np.stack(non,1));nameids.append(match[0])
 assert orig==digest(net)
 np.savez_compressed(root/'isolate.npz',cost=np.concatenate(out),energy=np.concatenate(en),count=np.concatenate(count),natural=np.concatenate(other),namescore=np.concatenate(nameids),anchors=ar(anchors))
 print('locked',flush=True)
if __name__=='__main__':main()
