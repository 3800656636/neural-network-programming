from sr_native import *
@torch.inference_mode()
def main():
 _,tgt,net=load();orig=digest(net)
 comp=torch.jit.load('../program27/PushT_Compiler27.pt',map_location='cuda').eval()
 bg=T(np.load(P/'data/train_bg.npy'));stats=json.load(open(P/'run/split.json'))
 mu,sd=T(stats['train_mean']),T(stats['train_std'])
 enc=load()[0]
 result=[]
 for b in range(6):
  f=np.load(root/'input'/f'x{(b//2)*8}.npz')
  z=encode_frames(enc,f['past'][:,0].copy(),bg).repeat_interleave(8,0)
  a=((T(f['a'])-mu)/sd).reshape(-1,4,6)
  y=encode_frames(tgt,np.load(root/'input'/f'crossview{b}.npz')['view'],bg).flatten(0,1)
  p,v=run(net,z,a)
  pred=[p]
  for j in range(3):
   ix,val=comp(v,L([j]*len(v)))
   change=torch.zeros_like(v).flatten(1,2).scatter_(1,ix[:,:,None].expand_as(val),val).view_as(v)
   pred.append(run(net,z,a,change)[0])
  result.append(ar((torch.stack(pred,1)-y[:,None]).square().mean(-1)).reshape(8,8,4))
 costs=np.stack(result)
 fixed=costs.mean((1,2)).argmin(-1)
 print(costs.mean((1,2)),fixed)
 assert orig==digest(net)
 past=np.load(root/'sealed.npz')['actions'][:,0,1]
 np.savez(root/'crosslock.npz',costs=costs,fixed=fixed,choice=past[:,fixed])
if __name__=='__main__':main()

