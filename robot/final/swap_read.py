"""Swap natural intermediate content within each simulation start. Fixed ordering, no label choices."""
from registry import *
from lock_d2 import seal
from holding import getnet,traces,operate,torch,np,loadrule,digest
from guide import embed
from encode import encoder
def seal_method():
 seal('swap_method',[Path('final')/p for p in ['swap_read.py','swap_grade.py','plan/swaps.md','plan/lock_loop.json','plan/lock_live.json','model/tri.pt','model/hold_cup.pt','holding.py','conditional.py']])
def donor_program(donor,mode,j=91):
 def inject(k,v):
  first=0 if mode.startswith('four')else 4 if mode=='last'else 3
  end=5 if mode=='last'else 4
  if k<first or k>=end:return v
  empty=v.clone()
  scale=float(mode[1:])*.01 if mode.startswith('d')else 1.
  dv=(donor[:,k,j]-v[:,j])*scale
  if mode=='rotation':dv=dv.roll(79,-1)
  a=(j+53)%144 if mode.endswith('remote')else j
  empty[:,a]+=dv
  return empty
 return inject
@torch.inference_mode()
def run(m,z,ids,actual=None):
 result=dict(ids=ids,base=[],arms={})
 for i,x in enumerate(z.split(8)):
  n=len(x);assert n%2==0
  twin=torch.arange(n,device=x.device)^1
  q,h,g,_=operate(m,x);f=g[:,-1,91]
  result['base'].extend(f.tolist())
  for tag in ['d25','d50','d75','d100','remote','rotation','four','four_remote','last']:
   p,s,t,_=operate(m,x,donor_program(h[twin],tag))
   gate=t[:,-1,91]
   a=result['arms'].setdefault(tag,dict(gate=[],norm=[],visual=[],change=[],error=[],local=[],path=[]))
   a['gate'].extend(gate.tolist())
   a['norm'].extend((s[:,:4]-h[:,:4]).flatten(1).norm(dim=1).tolist())
   a['change'].extend((s[:,4,91]-h[:,4,91]).norm(dim=1).tolist())
   a['visual'].extend((p-q).square().mean((1,2)).sqrt().tolist())
   if actual is not None:
    y=actual[i*8:i*8+n]
    v=y-x[:,-1];d=v[twin]-v
    for key,I in [('local',slice(91,92)),('path',slice(None))]:
     u=d[:,I];delta=(p-q)[:,I]
     a[key].extend(torch.stack(((delta*u).sum((1,2)),u.square().sum((1,2)),delta.square().sum((1,2))),1).tolist())
    a['error'].extend(((p-y).square().mean((1,2))-(q-y).square().mean((1,2))).tolist())
 return result
@torch.inference_mode()
def main():
 seal_method();m=getnet('tri');sig=digest(m)
 assert loadrule('cup')['gate']['at']==[91]
 v,u=traces('cup','verify')
 assert list(u)==[f'cup_{k}_{j}' for k in range(53021,53101)for j in range(2)]
 a=run(m,v[:,:3],u.tolist(),v[:,3]);print('verify',len(a['base']),flush=True)
 del v
 E=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 keys=[f'call_{i}_{j}_0' for i in range(69230,69290)for j in [0,1]]
 x=[]
 for k in keys:
  with np.load(D/'precondition'/(k+'.npz'))as data:x.append(embed(E,pca,data['frames']))
 b=run(m,torch.cat(x),keys);print('program',len(b['base']),flush=True)
 assert digest(m)==sig
 save(R/'swaps.json',dict(verification=a,program=b,sha=sig))
if __name__=='__main__':main()
