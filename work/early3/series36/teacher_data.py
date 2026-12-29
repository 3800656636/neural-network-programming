# Physical names and answer generation are separate from vocabulary translation and feedback.
from stats36 import *
from wordset import direct,speeds
# Up is positive y. Each matrix acts on a column vector.
matrices=np.array([[[1,0],[0,1]],[[-1,0],[0,-1]],[[0,1],[-1,0]],[[0,-1],[1,0]],[[-1,0],[0,1]],[[1,0],[0,-1]]])
def generate():
 for s in range(6101,6109):
  x=np.load(f'data/vault_{s}.npz');keys=np.load(f'data/judge_stories_{s}.npz')['vocabulary']
  alias=np.array([v+'向'+d for v in speeds for d in direct]);idx=np.array([np.where(keys==v)[0].item()for v in alias])
  xy=x['movement'][idx]
  rot=xy@matrices.transpose(0,2,1)
  target=np.linalg.norm(rot[:,:,None]-xy[None,None],axis=-1).argmin(2)
  assert np.array_equal(rot,xy[target])
  r=np.random.default_rng(s+112513)
  vec=xy@x['axes']
  def sample(k,op=None):
   pos=r.uniform(-35,35,(len(k),2))@x['axes']+x['shift']
   z=[pos-vec[k],pos]
   if op is not None:z.append(pos+vec[target[op,k]])
   z=np.stack(z,1)
   return (z+r.normal(0,.011,z.shape)).astype('f')
  # 64 disjoint sets of feedback histories for each operator.
  codes=np.tile(np.repeat(np.arange(6),32),(64,1)).reshape(-1)
  obs=sample(r.integers(0,8,size=len(codes)),codes).reshape(64,6,32,3,12)
  np.savez_compressed(f'data/qlecture_feedback_{s}.npz',observations=obs)
  test=np.tile(np.arange(8),64);r.shuffle(test)
  init=sample(test)
  policy=np.random.default_rng(402121).integers(0,6,(512,16))
  np.savez_compressed(f'data/qlecture_input_{s}.npz',start=init,policy=policy)
  np.savez_compressed(f'data/qlecture_vault_{s}.npz',word=alias,pos=test,vectors=vec,truth=target)
if __name__=='__main__':generate()
