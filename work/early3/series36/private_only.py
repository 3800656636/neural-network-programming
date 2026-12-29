# Deployed inference in a temporary directory. The judge, raw histories and language teacher are absent.
import numpy as np, torch
torch.set_num_threads(1)
@torch.inference_mode()
def run():
 dev=torch.jit.load('machine.pt',map_location='cpu')
 cache=np.load('state.npz')
 state=torch.tensor(cache['p'])
 st=state.clone()
 x=np.load('program.npz')
 ids=torch.tensor(np.load('access.npz')['programID'])
 read=torch.tensor(x['key']);write=torch.tensor(x['write'])
 def identical(x):
  # Exact memoization only. Equal inputs always reuse the same deterministic result irrespective of SIMD lanes.
  unique,back=torch.unique(x,dim=0,return_inverse=True)
  return dev(unique)[back]
 def original():
  return identical(state[:,0]),identical(state[:,1])
 def classify(v):
  return torch.cat([torch.cdist(f,read.flatten(1)).argmin(1)for f in v.flatten(1).split(1024)])
 a=classify(state[:,0]);b=classify(state[:,1])
 guard=torch.tensor(x['guard'])
 u,v=original()
 bank=dict(native=u,other=v,readA=a.byte(),readB=b.byte())
 for code in x.files:
  if '_'not in code:continue
  r=torch.tensor(x[code])
  k=r[ids,guard[ids,a].long(),b]
  # Replace only the destination, softly accepted by the original gates.
  tmp=state.clone()
  tmp[:,0]=write[k]
  y=dev(tmp[:,0]);vv=identical(tmp[:,1])
  assert torch.equal(vv,v)
  bank[code]=y
 table=torch.tensor(x['correct_0'])
 def program(i,j,flip=False):
  return table[ids,(guard[ids,i]^flip).long(),j]
 roots=torch.arange(8)
 for label,i,j in [('noB',a,torch.zeros_like(b)),('noA',torch.zeros_like(a),b),('exchanged',b,a),('negate',a,b),('shuffled',a,b.roll(1)),('randomName',(a+1)%8,(b+1)%8)]:
  k=program(i,j,label=='negate')
  if label=='randomName':k=(k-1)%8
  bank[label]=dev(write[k])
 rev=torch.tensor(x['foreign']);inv=rev.argsort()
 bank['unrelated']=dev(write[rev[program(inv[a],inv[b])]])
 # Stronger information regime, grants an extra query of the hidden object, then lookup.
 raw=torch.tensor(x['raw'])
 ka,kb=[torch.cdist(z,raw).argmin(1) for z in (u,v)]
 bank['extraRead']=raw[program(ka,kb)]
 bank['writeWrongAddress']=u
 bank['wrongOther']=dev(write[program(a,b)])
 for j in range(3):
  old=state[:,0].clone();old[:,j]=write[program(a,b),j]
  bank['tick'+str(j)]=dev(old)
 assert torch.equal(st,state)
 aa,bb=original()
 assert torch.equal(u,aa) and torch.equal(v,bb)
 bank['undo']=aa
 np.savez_compressed('reply.npz',**{k:v.numpy()for k,v in bank.items()})
if __name__=='__main__':run()
