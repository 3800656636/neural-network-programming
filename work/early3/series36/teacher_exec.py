# Independent of the task simulator and judge.
from sensor import *
from teach_protocol import lexicon,routes
from alone_build import verify
from itertools import permutations
torch.set_num_threads(1)
PERM=np.array(list(permutations(range(4))))
def redecide(a,b,n,prior):
 # a,b are inferred from latent addresses on independent feedback clips
 # Apply the preservation-of-speed and permutation priors, also present in the no-teacher condition.
 N,M=a.shape[:2]
 score=np.zeros((N,M,4,4))
 ix=np.arange(N)[:,None];iy=np.arange(M)[None]
 for j in range(n):score[ix,iy,a[:,:,j]%4,b[:,:,j]%4]+=1
 if prior is not None:score[:,np.arange(M)[:,None],np.arange(4)[None],prior]+=.75
 u=score[:,:,np.arange(4)[None],PERM].sum(-1)
 u+=np.random.default_rng(1135427).uniform(0,1e-7,size=u.shape)
 return PERM[u.argmax(-1)]
def lift(t):return np.concatenate([t,t+4],axis=-1)
@torch.inference_mode()
def measure(s):
 net=get(s);d=np.load(f'models/closed_program_{s}.npz')
 names=np.load(f'models/teach_{s}.npz')['keys'];ix=lexicon(names)
 read=torch.tensor(d['key'][ix]);bank=torch.tensor(d['bank'][ix])
 feedback=torch.from_numpy(np.load(f'data/qlecture_feedback_{s}.npz')['observations'])
 origin,recognized,loss=verify(net,read,bank,feedback.flatten(0,1))
 origin=origin.reshape(64,6,32);recognized=recognized.reshape(64,6,32)
 d0=np.load(f'data/qlecture_input_{s}.npz');state=torch.tensor(d0['start']);policy=d0['policy']
 tape=np.load('models/teacher_codes.npz')
 def address(z):
  _,p,_=net(z,True)
  return torch.cdist(p.flatten(1),read.flatten(1)).argmin(1)
 def write(z,k):
  y=net(z,program=bank[k])
  return y
 result={'address':address(state),'native':net(state)-state[:,1]}
 result['each']=torch.stack([write(state,torch.full((len(state),),i))-state[:,1]for i in range(8)])
 # Lexical commands and individual paraphrases each pass through the same frozen writing gate.
 for key in tape.files:
  k=tape[key]
  if key.startswith('lex_'):
   cmd=torch.from_numpy(k)
   out=write(state[:8],cmd)-state[:8,1]
   result[key]=out
  else:
   q=lift(k)
   memory=torch.as_tensor(q)
   sensors=result['address']
   i=torch.arange(len(sensors))
   val=[]
   for op in range(6):
    after=write(state,memory[op,sensors])
    val.append(after-state[:,1])
   result[key]=torch.stack(val)
 def rollout(program):
  h=state.clone();delta=[]
  for j in range(policy.shape[1]):
   op=policy[:,j]
   reg=program[np.arange(len(state)),op]
   lbl=address(h)
   act=torch.from_numpy(reg)[torch.arange(len(h)),lbl]
   y=write(h,act)
   delta.append(y-h[:,1]);h=torch.stack([h[:,1],y],1)
  return torch.stack(delta)
 def direct(program):
  return rollout(lift(program)[None].repeat(len(state),axis=0))
 for method in routes()+['none']:
  if method!='none':
   guess=tape['law_'+method+'_3_bijective']
   result[method+'__free']=direct(tape['law_'+method+'_3_free'])
   result[method+'__permuted']=direct(guess[::-1].copy())
  else:guess=None
  for n in [0,1,2,4,8,16,32]:
   q=redecide(origin,recognized,n,guess)
   result[f'{method}__adapt_{n}']=q
   # each set of 32 feedback cases is used by eight fresh initial conditions.
   result[f'{method}__seq_{n}']=rollout(lift(q).repeat(8,axis=0))
 atomicnp(f'raw/teacher_exec_{s}.npz',**result)
 print('execute',s,len(result),flush=True)
def run():
 for s in seeds:measure(s)
if __name__=='__main__':run()
