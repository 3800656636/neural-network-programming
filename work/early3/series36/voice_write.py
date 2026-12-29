# Execute new programs with the original write gates; no simulator fields or judge available.
from frozen_numpy import *
import time
def hidden(code,device):
 c=code.reshape(-1,3,48).astype('f')
 h=np.zeros_like(c[:,0])
 for j in range(3):h=gate(c[:,j],h,device)
 return h
def forward(x,d):
 i=x['ix'];score=softmax(20*x['score'])
 out=[]
 for fold in (0,1):
  a,b=score[fold][i[fold,:,0]],score[fold][i[fold,:,1]]
  gamma=(x['G'][:,None]*a).sum(2,keepdims=True)
  T=x['T']
  tables=np.eye(10)[T]
  mix=(b@tables[:,0])*(1.-gamma)+(b@tables[:,1])*gamma
  np.testing.assert_allclose(mix.sum(-1),1.,atol=1.e-5)
  out.append(mix.astype('f'))
 weight=np.stack(out)
 result={}
 for src in ('code','mean'):
  a=weight@x[src].reshape(10,144)
  result[src]=np.concatenate([hidden(w,d)for w in np.array_split(a.reshape(-1,144),64)]).reshape(2,128,500,48)
  result['bank_'+src]=hidden(x[src],d)
 return dict(weight=weight,**result)
def run():
 for i in range(6):
  tic=time.time()
  x=dense(f'models/say_{i}.npz')
  d=dense(f'models/voiceOutput_{i}.npz')
  out=forward(x,d)
  np.savez(f'raw/voiceWrite_{i}.npz',**out)
  print(i,round(time.time()-tic,2),flush=True)
if __name__=='__main__':run()
