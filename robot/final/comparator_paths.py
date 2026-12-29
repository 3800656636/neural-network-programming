"""Follow the three real inputs of the frozen comparator. No annotation access."""
from holding import torch,np,getnet,operate,actions,traces,digest
from guide import embed
from encode import encoder
from real_bind import real_model
from registry import *
from lock_d2 import seal
def run(m,z,a,j,source=None,mode='',control=''):
 B=len(z);u=m.action(a.flatten(-2))[:,:,None].expand(-1,-1,144,-1)
 old=m.observe(torch.cat((z[:,:-1],z[:,1:]-z[:,:-1],u[:,:-1]),-1))
 x=z[:,-1];hist=m.memory(old.transpose(1,2).flatten(-2))
 slots=(hist@m.queries.T/16).softmax(-1)
 bank=slots.transpose(1,2)@hist/slots.sum(1).unsqueeze(-1).clamp_min(.0001)
 ctx=m.context(torch.cat((x+m.pos,hist,slots@bank,u[:,-1]),-1))
 prev=torch.zeros_like(hist);d=torch.zeros_like(x)
 vs=[];mem=None
 def inject(t,alt):
  diff=alt-t[:,j];y=t.clone()
  adr=(j+53)%144 if control=='remote'else j
  if control=='rotate':diff=diff.roll(79,1)
  y[:,adr]+=diff
  return y
 for k in range(5):
  tick=m.step[k].expand(B,144,64)
  prop=m.make(torch.cat((ctx,prev,d,tick),-1))
  if mode=='all_v'or(k==4 and mode in ['final','both'])or(k==3 and mode=='proposal4'):
   prop=inject(prop,source['v'][:,k])
  vs.append(prop[:,j])
  if k==4:taps=torch.cat((ctx[:,j],prev[:,j],prop[:,j]),1)
  gate=m.compare(torch.cat((ctx,prev,prop),-1)).softmax(-1)
  prev=prev*gate[...,:1]+prop*gate[...,1:]
  if k==3:
   if mode in ['memory','both']:prev=inject(prev,source['memory'])
   mem=prev[:,j]
  delta=m.generator(torch.cat((prev,x,u[:,-1]),-1))
  d=(delta+m.mix(delta.transpose(1,2).reshape(B,128,12,12)).flatten(2).transpose(1,2))*m.scale.exp()
 return x+d,gate[:,j,1],dict(v=torch.stack(vs,1),memory=mem,taps=taps)
def factorial(m,taps,twin):
 arm={}
 for mask in range(8):
  v=taps.split((512,256,256),-1)
  cat=torch.cat([a[twin]if mask&(1<<j)else a for j,a in enumerate(v)],-1)
  q=m.compare(cat)
  arm[str(mask)]=torch.stack([q[:,1]-q[:,0],q.softmax(-1)[:,1]],1)
 return arm
def decompose(m,z,j,real=False,future=None):
 records=dict(baseline=[],factor={str(i):[]for i in range(8)},recurrent={},agree=[])
 for i,x in enumerate(z.split(8)):
  n=len(x);assert not n%2
  twin=torch.arange(n,device=x.device)^1
  a=x.new_zeros(n,3,4,7)if real else actions(x)
  p,h,g,_=m(x,a)
  pred,gate,states=run(m,x,a,j)
  delta=[float((pred-p[:,-1]).abs().max()),float((gate-g[:,-1,j,1]).abs().max())]
  assert max(delta)<1.e-5
  cases=factorial(m,states['taps'],twin)
  for name,expected in [('0',gate),('7',gate[twin])]:
   check=float((cases[name][:,1]-expected).abs().max());delta.append(check)
   assert check<.00002,check
  records['agree'].append(delta)
  for k,val in cases.items():records['factor'][k].extend(val.tolist())
  records['baseline'].extend(gate.tolist())
  src={k:s[twin]for k,s in states.items()}
  for mode in ['memory','both','all_v','proposal4','final']:
   for ctrl in ['','remote','rotate']:
    r,f,_=run(m,x,a,j,src,mode,ctrl)
    k=mode+('_'+ctrl if ctrl else'')
    row=records['recurrent'].setdefault(k,dict(gate=[],visual=[],local=[],path=[]))
    row['gate'].extend(f.tolist());row['visual'].extend((r-pred).square().mean((1,2)).sqrt().tolist())
    if future is not None:
     v=future[i*8:i*8+n]-x[:,-1]
     d=v[twin]-v
     for name,index in [('local',slice(j,j+1)),('path',slice(None))]:
      u=d[:,index];shift=(r-pred)[:,index]
      row[name].extend(torch.stack([(u*shift).sum((1,2)),u.square().sum((1,2)),shift.square().sum((1,2))],1).tolist())
 return records
@torch.inference_mode()
def main():
 seal('comparator',[Path('final')/p for p in ['plan/comparator.md','comparator_paths.py','comparator_grade.py','plan/lock_main.json','plan/lock_swap_method.json','plan/lock_d2_prediction.json','plan/lock_w_prediction.json']])
 out={};m=getnet('tri')
 z,ids=traces('cup','verify')
 out['verification']=decompose(m,z[:,:3],91,future=z[:,3]);del z
 print('verified',len(ids),flush=True)
 E=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 x=[]
 for k in range(69230,69290):
  for i in [0,1]:
   with np.load(D/f'precondition/call_{k}_{i}_0.npz')as data:x.append(embed(E,pca,data['frames']))
 out['program']=decompose(m,torch.cat(x),91)
 del E,pca,m,x
 print('reconstructed program',flush=True)
 c=real_model();assert digest(c)==read(M/'cbind_wrist.json')['sha']
 for name in ('first','second'):
  with np.load(D/('droid2/hand_z.npz'if name=='first'else'wrist/blind_z.npz'))as f:
   z=torch.as_tensor(f['x'][:,1]if name=='first'else f['x'][:,3:6],device='cuda',dtype=torch.float32)
  out[name]=decompose(c,z,99,True)
  print(name,len(z),flush=True)
 save(R/'comparator.json',out)
if __name__=='__main__':main()
