# Conditional program memory for the frozen anonymous sensor. Compilation and execution have no access to the judge.
from sensor import *
from cdeploy import compile_table,grade
import relate as R
from functools import partial
@torch.no_grad()
def calibrate(net,start,target,x):
 # Damped finite differences. No target Jacobian or backpropagation; only external writable codes are changed.
 def response(p):
  h=x.expand(len(p),-1,-1)
  return net(h,program=p.reshape(-1,3,24))-h[:,1]
 code=start.reshape(-1,72);n=len(start);path=[code]
 unit=torch.eye(72)*.01
 for t in range(3):
  y=response(code)
  probes=torch.cat([code[:,None]+unit,code[:,None]-unit],1).flatten(0,1)
  plus,minus=response(probes).reshape(n,-1,12).chunk(2,1)
  D=(plus-minus)/.02
  inv=D.transpose(1,2)@D+torch.eye(12)[None]*.0001
  delta=D@torch.linalg.solve(inv,(target-y).unsqueeze(2))
  code=code+delta.squeeze(2)
  path.append(code)
 return torch.stack(path).reshape(4,n,3,24)
@torch.inference_mode()
def compile_memory(s):
 net=get(s);m=np.load(f'raw/motif_{s}.npz');obs=events(s,'feedback')
 z=np.load(f'raw/cycle_{s}_shared_main.npz')
 names=z['order'];idx=z['key']
 assert np.array_equal(idx,z['hybrid6144'])
 read=torch.from_numpy(m['param'][idx]);write=torch.from_numpy(z['code'])
 expected=torch.stack([(obs[m['feedback']==k,2]-obs[m['feedback']==k,1]).mean(0)for k in idx])
 rawkey=torch.stack([(obs[m['feedback']==k,1]-obs[m['feedback']==k,0]).mean(0)for k in idx])
 p=calibrate(net,write,expected,obs[:1,:2])
 orig=torch.from_numpy(m['param'])
 bad=np.load(f'raw/cycle_{s}_independent_main.npz')
 non=orig[bad['key']]
 q=np.load(f'raw/unaligned_{s}.npz')
 short={}
 for i,n in enumerate(q['sizes'][:3]):
  j=q['picks'][0,0,i,3].astype(int)
  short[f'budget{n}']=orig[j]
 atomicnp(f'models/teach_{s}.npz',keys=names,read=read,flow=write,cal1=p[1],cal3=p[3],eff=expected,rawkey=rawkey,unshared=non,**short)
def draw_rules(size,seed,allowfixed=False):
 r=np.random.default_rng(seed)
 design=np.array(list(itertools.permutations(range(8))))
 if not allowfixed:design=design[(design!=np.arange(8)).all(1)]
 return design[r.choice(len(design),size,replace=False)]
@torch.inference_mode()
def execute(s,rule,steps,mode,start):
 net=get(s);data=np.load(f'models/teach_{s}.npz')
 q=rule
 # Install a register file, one per episode. Subsequent calls see only the memory and their own observations.
 if mode=='raw':
  keys=torch.from_numpy(data['rawkey']);bank=torch.from_numpy(data['eff'])
 elif mode in ['unshared','budget32','budget128','budget512']:
  keys=bank=torch.from_numpy(data[mode])
 else:
  keys=torch.from_numpy(data['read'])
  bank=torch.from_numpy(data[mode]) if mode in ['flow','cal1','cal3'] else keys
 if mode=='swap':bank=bank.roll(1,0)
 mem=bank[q].contiguous()
 h=start.clone();traj=[start[:,1]];selected=[]
 rows=torch.arange(len(start))
 for j in range(steps):
  if mode=='raw':
   addr=torch.cdist(h[:,1]-h[:,0],keys).argmin(1)
   y=h[:,1]+mem[rows,addr]
  else:
   native,p,_=net(h,True)
   addr=torch.cdist(p.flatten(1),keys.flatten(1)).argmin(1)
   coded=net(h,program=mem[rows,addr])
   y=native if mode=='none' else coded
   if mode=='skipIdentity':
    y=torch.where((q[rows,addr]==addr)[:,None],native,coded)
  traj.append(y);selected.append(addr)
  h=torch.stack([h[:,1],y],1)
 return torch.stack(traj),torch.stack(selected)
def rules_text(names,rules):
 return np.array([['若'+names[i]+'则'+names[j] for i,j in enumerate(row)] for row in rules])
def parse(commands,names):
 # A deliberately restricted IF ... THEN ... vocabulary, with no physical conversions or reference labels.
 lex={w:i for i,w in enumerate(names)}
 reg=np.tile(np.arange(8,dtype=int),(len(commands),1))
 for j,text in enumerate(commands):
  for item in text:
   assert item[0]=='若'
   a,b=item[1:].split('则')
   reg[j,lex[a]]=lex[b]
 return reg
def sample(s,N=256,seed=678232):
 # Hold-out trajectories use unlabeled history. One address per native discovered state for balanced starts.
 z=events(s,'held')[:,:2];m=np.load(f'raw/motif_{s}.npz')
 h=np.stack([np.flatnonzero(m['held']==i)[:N]for i in range(8)],1).flatten()
 names=np.load(f'models/teach_{s}.npz')['keys']
 rules=draw_rules(N,seed)
 text=rules_text(names,rules)
 code=parse(text,names)
 assert np.array_equal(code,rules)
 table=torch.from_numpy(np.repeat(code,8,axis=0))
 return names,z[h],h,table
@torch.inference_mode()
def run():
 for s in seeds:
  compile_memory(s)
  names,start,order,table=sample(s)
  out={}
  for mode in ['none','read','raw','flow','cal1','cal3','swap','unshared','budget32','budget128','budget512']:
   L=128 if mode in ['read','cal3','flow','raw'] else 16
   v,a=execute(s,table,L,mode,start)
   out[mode+'_trajectory']=v;out[mode+'_address']=a.byte()
  atomicnp(f'raw/teach_{s}.npz',index=order,rules=table.byte(),names=names,**out)
  # Modification of a single direction-speed pair, cancellation and whole task fall-through.
  q=torch.arange(8).expand(len(start),8).clone()
  q[:,0]=1;q[:,1]=0
  base=get(s)(start)
  altered,lookup=execute(s,q,1,'skipIdentity',start)
  back=get(s)(start)
  atomicnp(f'raw/undo_{s}.npz',base=base,edited=altered[-1],recalled=back,lookup=lookup[0])
  print('finished',s,flush=True)
if __name__=='__main__':run()
