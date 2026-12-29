# Recover the independently simulated sensor episodes as raw history plus future. No parallel text or truth in the output.
from streams import *
def run():
 for s in seeds:
  r=np.random.default_rng(610956+s)
  # Exact RNG state at observation entry. Sampling consumes a state vector and one L-by-N uniform matrix for each of three motion corpora.
  for i in range(3):r.integers(8,size=N);r.random((L,N))
  z=np.load(f'data/vault_{s}.npz');a=z['axes'];b=z['shift']
  y=np.load(f'data/judge_stories_{s}.npz')
  out={}
  for key,name in [('b','motion'),('b0','uniformMotion')]:
   v=movement[y[key]].reshape(-1,2);n=len(v)
   x=r.uniform(-15,15,(n,2));pix=(x[:,None,:]+np.array([-1.,0.])[None,:,None]*v[:,None,:])@a+b+r.normal(scale=.011,size=(n,2,12))
   z1=(x+v)@a+b+np.random.default_rng(960142+s+int(name=='motion')).normal(scale=.011,size=(n,12))
   out[name]=np.concatenate([pix[:L+1],z1[:L+1,None]],axis=1).astype('float32')
  atomicnp(f'data/seq_{s}.npz',**out)
if __name__=='__main__':run()
