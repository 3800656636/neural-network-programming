from lx_scenes import *
if __name__=='__main__':
 e=Record();dest=o/'fresh';dest.mkdir(exist_ok=True)
 for k in range(1000,1256,8):
  rows=list(zip(*(scene(e,i)for i in range(k,k+8))))
  a,b=[{key:np.stack([w[key]for w in v])for key in v[0]}for v in rows]
  np.savez_compressed(dest/f'b{k}.npz',a=a['a'],past=a['past'],goal=a['future'][:,:,-1])
  np.savez_compressed(dest/f'j{k}.npz',**b)
  if k%32==8:print(k,flush=True)

