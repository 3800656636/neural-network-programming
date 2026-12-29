"""Frozen policy. Receives requested role strings and RGB streams only.
This module cannot import the simulator. The BDDL task ID and scoring state stay in the driver.
"""
import torch,numpy as np,hashlib
from wordflow import loadflow,write,match,candidates,inputs
from base import M,read,digest,tensors
from encode import encoder,batch
from guide import embed
from prepare import project
from reconcile import Repair
from mix import Interpreter,bind,decode
def imagehash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
class Machine:
 def __init__(self,keys=('tri','k4')):
  torch.manual_seed(231);self.net=encoder()
  self.pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
  self.repairs={};self.ms={};self.hash={}
  if 'tri'in keys:
   self.tri=loadflow();self.ms['tri']=self.tri[0];self.lex=read(M/'family.json')
   for t in ('cup','pan'):self.repairs[t]=Repair(self.ms['tri'],t)
  if 'k4'in keys:
   self.k4=Interpreter('A',self.net);self.ms['k4']=self.k4.m;self.repairs['bowl']=Repair(self.k4.m,'bowl')
  self.hash={k:digest(m)for k,m in self.ms.items()}
  assert all(not v.requires_grad for m in self.ms.values()for v in m.parameters())
 def verify(self):
  assert self.hash=={k:digest(m)for k,m in self.ms.items()}
 def opcode3(self,x,a,word,mode):
  m,w,adr,vocab,t=self.tri
  probs=torch.softmax(-tensors(self.lex['cost'])[:,list(self.lex['lexicon']).index(word)],0)
  role=int(probs.argmax())
  assert self.lex['words'][role]==word,(word,probs)
  if mode=='direct':return role,0.,3,dict(bypass=True)
  if mode=='substitute'and role in (0,1):role=1-role
  out,rest,s=write(m,w,adr,x,a,vocab[role:role+1],mode=mode)
  order=torch.randperm(len(t),device='cuda')
  V=candidates(m,x,a,t[order]);idx,lost,beta=match(V,out,rest)
  seq=order.tolist()+[len(t)];k=seq[int(idx)]
  return k,0.,3,dict(prob=probs.tolist(),readout=lost[0].cpu().numpy()[np.argsort(seq)].tolist(),sites=s[0].tolist(),forecast=float((out-rest[:,None]).norm()))
 def opcode4(self,x,a,word,mode):
  # Previous K4 phrase 冻结的混合指令 and direct translation for the second role.
  if word=='移放':
   if mode=='direct':return 0,.21,1,dict(bypass=True)
   predictions,diag=bind(self.k4,x,a,('移放','推合'),.21,mode,True)
   k,j,w,cost=decode(self.k4,x,a,predictions);diag['loss']=cost
   return k,w,j,diag
  if mode=='direct':return 1,0.,2,dict(bypass=True)
  k,r=self.k4.opcode(x,a,word,mode);return k,0.,2,r
 @torch.inference_mode()
 def command(self,key,frames,word,mode='write'):
  z=embed(self.net,self.pca,frames);x,a=inputs(z)
  k,w,aux,info=(self.opcode3 if key=='tri'else self.opcode4)(x,a,word,mode)
  t=({0:'cup',1:'pan'}if key=='tri'else {0:'bowl'}).get(k)
  record=dict(choice=k,aux=aux,rate=w,word=word,via=mode,frame=imagehash(frames),details=info)
  return dict(choice=k,aux=aux,rate=w,key=key),t,z,record
 @torch.inference_mode()
 def guide(self,key,z,pair,method='edited'):
  # No scene ID or ground truth. Both cameras are always provided for the same time budget.
  v=project(batch(self.net,pair[1:]).half().float(),self.pca).half().float()
  t=self.repairs[key]
  r=t.solve(z,v,method in ('misplaced','shuffled','channel','flipped'),source='sameview' if method=='sameview' else 'joint')
  m=r['log']
  # The same per-axis actuator limits are used for all conditions.
  if method=='fixed':u=torch.zeros_like(m['raw'])
  elif method=='raw':u=m['raw']
  elif method=='raw08':u=.8*m['raw']
  elif method=='average':u=.4*m['raw']+.6*m['teacher']
  elif method in ('misplaced','shuffled','channel','flipped'):u=m[method]
  elif method in ('sameview','edited'):u=m['edited']
  elif method=='wrist':u=m['teacher']
  elif method=='screen':u=m['protected']
  else:raise ValueError(method)
  action=u.clamp(-.026,.026)[0]
  info=dict(cameras=imagehash(pair),method=method,body=key,positions=r['sites'][0].tolist(),
            signals={k:y[0].tolist()for k,y in m.items()})
  return action.tolist(),info
