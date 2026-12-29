from stats36 import *
from frozen_numpy import *
from voice_write import hidden
def newprogram():
 d=dense('data/voiceAP.npz')
 ids={q:i for i,q in enumerate(d['names'])}
 rules=np.full((128,2,10),-1,int)
 for j,x in enumerate(d['commands']):
  for a in range(2):
   for k in x[a]:
    u,v=k[1:].split('则')
    rules[j,a,ids[u]]=ids[v]
 assert (rules>=0).all()
 return np.array([np.isin(d['names'],z)for z in d['groups']]),rules
def kernel(x,v,y,q):
 x=x.reshape(len(x),-1).astype(float);u=x.mean(0);X=unit(x-u)
 V=unit(v.reshape(len(v),-1).astype(float)-u)
 Q=unit(q.reshape(160,-1).astype(float)-u)
 K=lambda a,b:np.exp(6*(a@b.T-1))
 Y=np.eye(10)[y];T=K(X,X)+.05*np.eye(len(X))
 parts=np.linalg.solve(T,np.concatenate([Y,K(X,V[:80])],axis=1))
 W=parts[:,:10]
 base=K(V,X)@W
 left=K(V,V[:80])-K(V,X)@parts[:,10:]
 return base,K(Q,X).reshape(2,80,-1)@W,left,X,V
def refresh(base,left,q,n):
 a=np.linalg.solve(left[:n,:n]+.05*np.eye(n),np.eye(10)[q[:n]]-base[:n])
 return base[80:]+left[80:,:n]@a
def verify(X,V,y,label,n,out):
 Xb=np.concatenate([X,V[:n]])
 W=np.linalg.solve(np.exp(6*(Xb@Xb.T-1))+.05*np.eye(len(Xb)),np.eye(10)[np.r_[y,label[:n]]])
 direct=np.exp(6*(V[80:]@Xb.T-1))@W
 np.testing.assert_allclose(out,direct,atol=2.e-7,rtol=1.e-6)
def trial(i):
 data=dense(f'raw/voiceNative_{i}.npz')
 raw=dense(f'data/voiceArrays_{i}.npz')
 q=dense(f'data/voiceChallenge_{i}.npz')
 y=np.load(f'raw/voicePseudo_{i}.npz')['exact4_0']
 conf=dense('data/voicePrograms.npz')
 F=conf['operator'][conf['trigger'][y[q['A']]]]
 rng=np.random.default_rng(55738120+i)
 shuf=rng.permutation(80)
 ix=np.stack([np.stack([rng.permutation(420),rng.permutation(420)])for j in range(128)])
 G,T=newprogram()
 out={};cal={};states={}
 for src,h,suffix in [('self',data,''),('random',data,'_start'),('raw',raw,'')]:
  b,r,l,X,V=kernel(h['A'+suffix],h['V'+suffix],y,q[src])
  np.testing.assert_allclose(b,np.load(f'raw/voiceReaders_{i}.npz')[src+'_rbf'][1],rtol=1.e-5,atol=2.e-7)
  score=np.stack([w[:,u]for w,u in zip(r,F)])
  guess=dict(both=score.mean(0).argmax(1),one=score[0].argmax(1),itself=b[:80].argmax(1),shuffled=score.mean(0)[shuf].argmax(1),wrong=np.mean([w[:,u]for w,u in zip(r,F[::-1])],0).argmax(1))
  def collect(tag,x):
   key=src+'_'+tag
   out[key]=x.argmax(1)
   if tag not in ('base','both80')or src!='self':return
   p=softmax(x*20)
   a,r0=p[ix[:,0]],p[ix[:,1]]
   mix=np.eye(10)[T]
   presence=(G[:,None,:]*a).sum(2,keepdims=True)
   weight=((r0@mix[:,0])*(1.-presence)+(r0@mix[:,1])*presence).astype('f')
   content=np.load(f'models/say_{i}.npz')['code'].reshape(10,144)
   bank=weight@content
   device=dense(f'models/voiceOutput_{i}.npz')
   states[tag]=np.concatenate([hidden(chunk,device)for chunk in np.array_split(bank.reshape(-1,144),36)]).reshape(128,420,48)
   out['winner_'+tag]=weight.argmax(-1)
  collect('base',b[80:])
  for m,u in guess.items():
   cal[src+'_'+m]=u
   for n in (10,20,40,80):
    v=refresh(b,l,u,n)
    if m=='both'and n==80:verify(X,V,y,u,n,v)
    collect(m+str(n),v)
 np.savez_compressed(f'raw/voiceAPred_{i}.npz',pairs=ix,**out)
 np.savez_compressed(f'raw/voiceACal_{i}.npz',**cal)
 np.savez(f'raw/voiceAState_{i}.npz',**states)
 print(i,flush=True)
if __name__=='__main__':
 for i in range(6):trial(i)

