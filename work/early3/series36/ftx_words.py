from ftx_feedback import *
@torch.inference_mode()
def main():
 net,reader,comp,d=modules();orig=digest(net)
 off=T(np.load(out/'feedback.npz')['offset'])
 rows=[];cal=[];cmdscale=[]
 for k in range(0,216,8):
  z,a,v,w,u,y=parts(net,k,k>=24)
  ref=d['mx']+(v-d['my'])@d['back']
  pack=[]
  for j in [-1,0,1,2]:
   dx=program(comp,ref,j)@d['forward']if j>=0 else None
   p,h=run(net,z,a,dx)
   pc=gen(net,w,u,h[:,-1]+off).flatten(1)
   # For no calibration and for only feedback, test original and the three programs.
   scores=torch.stack([p,pc],1).view(8,8,2,-1)
   if k>=24:dist=(scores[:,None]-y[:,:,None,None]).square().mean(-1)
   else:dist=(scores-y.reshape(8,8,1,-1)).square().mean(-1)
   pack.append(ar(dist))
   if j>=0 and k>=24:cmdscale.append(ar(dx.flatten(1).norm(dim=1)))
  (rows if k>=24 else cal).append(np.stack(pack,-1))
 assert orig==digest(net)
 np.savez_compressed(out/'words.npz',scores=np.concatenate(rows),cal=np.concatenate(cal),magnitudes=np.array(cmdscale).reshape(24,3,64))
 print('done',flush=True)
if __name__=='__main__':main()
