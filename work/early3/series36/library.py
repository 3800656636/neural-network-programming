from corridor import *
from tick import load_machine,split
import sqlite3,struct
# Only fixed length, single-transition statements in the search space. D6 evaluates richer branching separately.
names=['move','double','reverse','slow','fast','edge_reverse_move','edge_reverse_stay','edge_slow_move','edge_fast_move','fast_reverse_move','slow_reverse_move','fast_move','slow_move','fast_slow_reverse','slow_fast_reverse','fast_reverse_stay']
Voc=np.asarray([[0,1,0,0,1],[0,1,0,0,2],[0,2,0,0,1],[0,3,0,0,1],[0,4,0,0,1],[1,2,1,0,1],[1,2,0,0,1],[1,3,1,0,1],[1,4,1,0,1],[2,2,1,0,1],[3,2,1,0,1],[2,1,0,0,1],[3,1,0,0,1],[2,3,2,0,1],[3,4,2,0,1],[2,2,0,0,1]],int)
V=len(Voc);A=np.arange(96,dtype='uint8')
def makecode(c):
 c=np.asarray(c);n,L=c.shape
 assert L<=7
 z=np.tile(STOP,(n,8,1));z[:,:L]=Voc[c]
 return z
def semantic():
 y=[]
 for i in range(V):
  f,_=simulate(A.astype(int),makecode(np.full((96,1),i)),5);y.append(f[-1,:,0])
 return np.stack(y)
@torch.inference_mode()
def rollout(M,st,P,mode='fact',limit=16):
 # Generic machine from discrete states: no camera error and no prewritten actions
 state=tk(st);program=tk(P);ii=torch.arange(len(st))
 pc=torch.zeros_like(state);count=pc.clone();done=pc.bool();trace=[]
 for j in range(limit):
  t=program[ii,pc]
  _,act,newpc,c,end=split(M[mode](state,t,pc,count),[3,5,8,5,2])
  next=M['body'].code(state,act)
  state=torch.where(done,state,next);pc=torch.where(done,pc,newpc);count=torch.where(done,count,c)
  done=done|end.bool()
  trace.append(torch.stack([state,act,pc,count,done],1).byte().numpy())
  if done.all():break
 return np.stack(trace)
def compare(machine,seed):
 # Cache learned responses only after sweeping each symbol over all addresses, counter values and state IDs.
 y=[];errs=0;cases=0
 for l in range(1,8):
  op=np.repeat(np.arange(V),NS);st=np.tile(A,V).astype(int)
  codes=np.zeros((V*NS,l),int);codes[:,-1]=op
  z=makecode(codes)
  # Replace previous locations by pause, which does not modify state.
  z[:,:l-1]=[0,0,0,0,1]
  got=rollout(machine,st,z);ref,ts=simulate(st,z,16)
  valid=(np.arange(len(got))[:,None]<ts)
  errs+=int((got[valid]!=ref[valid]).any(axis=1).sum());cases+=int(valid.sum())
  y.append(got[-1,:,0].reshape(V,NS))
 assert errs==0 and np.all(np.array(y)==y[0]),(seed,errs)
 return y[0],cases
def execute_lib(T,c,start=A):
 # Parallel composition. Optional start matrix [task,examples] or [examples].
 c=np.asarray(c)
 v=np.broadcast_to(start,(*c.shape[:-1],np.shape(start)[-1]))
 for j in range(c.shape[-1]):v=T[c[...,j,None],v]
 return v
def enum4():
 x=np.arange(V**4)
 return ((x[:,None]//V**np.arange(3,-1,-1))%V).astype('uint8')
def makepool(n=220000,seed=67173):
 r=np.random.default_rng(seed)
 mat=semantic()
 c=np.concatenate([np.pad(enum4(),((0,0),(0,3))),r.integers(V,size=(n,7),dtype=np.uint8)])
 z=execute_lib(mat,c);z[:V**4]=execute_lib(mat,c[:V**4,:4])
 _,idx=np.unique(z.view('V96').reshape(-1),return_index=True)
 return c,idx,z
def makebank():
 Y=semantic();stat=[];tabs=[]
 for seed in S:
  M=load_machine(seed)
  T,cases=compare(M,seed);assert np.all(T==Y);tabs.append(T)
  stat.append(dict(seed=seed,ticks=cases,errors=int(np.sum(T!=Y)),states=NS,symbols=V))
 dump('summary/F_table.csv',stat)
 atomicnp('data/frozen_library.npz',machines=np.stack(tabs),simulator=Y,names=np.array(names),vocab=Voc)
if __name__=='__main__':
 makebank()
 c,i,z=makepool()
 print('equiv 4',sum(i<65536),'4+7',len(i))


