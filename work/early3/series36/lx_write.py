from lx_read import *
opposite=[1,0,3,2,5,6,5,8,7,7,7,12,11,10,15,14,17,18,17,20,19]
def compile_delta(v,src):
 # A word picks one native donor for each scene, among 16 candidates.
 batch=v.size(0)//16;row=torch.arange(batch,device=v.device)[:,None]*16
 r=row.expand_as(src).reshape(-1);j=(row+src).reshape(-1)
 full=(v[j]-v[r]).flatten(1,2)
 top=full.square().sum(-1).topk(12,dim=1).indices
 sparse=torch.zeros_like(full)
 sparse.scatter_(1,top[:,:,None].expand(-1,-1,120),full.gather(1,top[:,:,None].expand(-1,-1,120)))
 last=torch.zeros_like(full);last[:,-64:]=full[:,-64:]
 return r,j,sparse.view(-1,5,64,120),last.view(-1,5,64,120)
@torch.inference_mode()
def main():
 enc,tgt,net=load();orig=digest(net);bg=T(np.load(P/'data/train_bg.npy'))
 for s in [0,1]:
  score=T(np.load(o/f'scores{s}.npz')['score'][128:]);f=np.load(o/f'bridge{s}.npz')
  idx=L(f['anchors'][:21]);weights=T(f['post'][:21]).gather(1,idx)
  made=T(f['flow'][:21])
  rows=[]
  for k in range(640,896,8):
   d=parts(k);z,a,(p,v)=getrows(net,d,s)
   src=score[k-640:k-632].argmax(1)
   r,j,sp,full=compile_delta(v,src)
   def wrong(x):return x.reshape(8,21,5,64,120)[:,opposite].reshape_as(x)
   # Rank likely addresses by graph posterior times active native count.
   loc=L(getidx(s,k)[::16]);mask=(loc[:,None,None]==idx[None,:,:,None,None])
   ix=((1+mask.sum((3,4)))*weights).argmax(-1);ii=torch.arange(21,device='cuda')[None,:]
   active=mask[torch.arange(8,device='cuda')[:,None],ii,ix].reshape(-1,5,64,1)
   template=made[ii,ix].reshape(-1,1,1,120)
   lit=active*(template-v[r])
   alt=active*(wrong_template(template)-v[r])
   def execute(change):return run(net,z[r],a[r],change)[0]
   edits=dict(base=p[r],sparse=execute(sp),swap=execute(wrong(sp)),scramble=execute(sp.roll(31,2)),
     last=execute(full),lastswap=execute(wrong(full)),lastscramble=execute(full.roll(31,2)),
     literal=execute(lit),other=execute(alt),donor=p[j])
   # Only after the predictions and donors are fixed, encode the 16 evaluation outcomes.
   target=np.load(o/'in'/f'x{k}.npz')['future'][:,s,:16].copy()
   goal=torch.cat([encode_frames(tgt,b,bg)for b in np.array_split(target,4)])
   outp=torch.stack(list(edits.values()),1).reshape(8,21,len(edits),1536)
   err=(outp-goal.reshape(-1,1536)[j].reshape(8,21,1,-1)).square().mean(-1)
   near=torch.cat([(b[:,:,:,None]-g[:,None,None]).square().mean(-1).argmin(-1)for b,g in zip(outp.chunk(4),goal.chunk(4))])
   shift=outp-outp[:,:,:1];toward=outp[:,:,-1:]-outp[:,:,:1]
   align=(shift*toward).sum(-1)/toward.square().sum(-1).clamp_min(1e-9)
   rows.append(dict(err=ar(err),near=ar(near),align=ar(align),donor=ar(src),active=ar(active.flatten(1).sum(1).reshape(8,21))))
   if k%64==0:print(s,k,flush=True)
  np.savez(o/f'write{s}.npz',keys=list(edits),**{key:np.concatenate([r[key]for r in rows])for key in rows[0]})
 assert orig==digest(net)
def wrong_template(t):
 return t.reshape(8,21,120)[:,opposite].reshape_as(t)
if __name__=='__main__':main()

