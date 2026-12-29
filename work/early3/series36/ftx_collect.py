from sr_native import *
out=Path('flowtransfer')
def extract(enc,tgt,net,k,bg,mu,sd):
 f=np.load(root/'input'/f'x{k}.npz');a=((T(f['a'])-mu)/sd).reshape(-1,4,6)
 rows=[]
 for s in [0,1]:
  z=encode_frames(enc,f['past'][:,s].copy(),bg).repeat_interleave(8,0)
  y=encode_frames(tgt,f['observe'if k<24 else 'goals'][:,s].copy(),bg)
  pred,v=run(net,z,a)
  rows.append(dict(v=ar(v),z=ar(z[::8]),pred=ar(pred),y=ar(y)))
 np.savez(out/f'd{k}.npz',a=ar(a),**{key:np.stack([r[key]for r in rows])for key in rows[0]})
@torch.inference_mode()
def main():
 enc,tgt,net=load();orig=digest(net)
 bg=T(np.load(P/'data/train_bg.npy'));stats=json.load(open(P/'run/split.json'))
 mu,sd=T(stats['train_mean']),T(stats['train_std'])
 t=time.time()
 for k in range(0,216,8):
  extract(enc,tgt,net,k,bg,mu,sd)
  if k%48==0:print(k,round(time.time()-t,1),flush=True)
 assert orig==digest(net)
if __name__=='__main__':main()
