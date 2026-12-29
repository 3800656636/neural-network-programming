from frozen_numpy import *
from stats36 import *
def models(tr,q,y):
 # Fixed kernel, no tuning on evaluation speakers.
 tr=tr.reshape(len(tr),-1).astype(float)
 q=q.reshape(len(q),-1).astype(float)
 mu=tr.mean(0)
 X=unit(tr-mu);V=unit(q-mu)
 Y=np.eye(10)[y]
 K=X@X.T;B=V@X.T
 Z=unit(Y.T@X)
 NN=np.argpartition(-B,4,axis=1)[:,:5]
 return {'centroid':V@Z.T,'near5':Y[NN].mean(1),'linear':B@np.linalg.solve(K+.05*np.eye(len(y)),Y),'rbf':np.exp(6*(B-1))@np.linalg.solve(np.exp(6*(K-1))+.05*np.eye(len(y)),Y)}
def compile_program():
 d=dense('data/voicePrograms.npz')
 ids={s:j for j,s in enumerate(d['names'])}
 G=np.stack([np.isin(d['names'],g).astype(float)for g in d['groups']])
 T=np.full((128,2,10),-1,'i2')
 for j,line in enumerate(d['commands']):
  for k,branch in enumerate(line):
   for text in branch:
    assert text[0]=='若'
    a,b=text[1:].split('则')
    T[j,k,ids[a]]=ids[b]
 assert T.min()>=0
 return G,T
def run(i):
 r=np.random.default_rng(295813+i)
 data=dense(f'raw/voiceNative_{i}.npz')
 raw=dense(f'data/voiceArrays_{i}.npz')
 y=np.load(f'raw/voicePseudo_{i}.npz')['exact4_0']
 assert set(y.tolist())==set(range(10))
 pred={}
 for name,db,suffix in [('self',data,''),('random',data,'_start'),('raw',raw,'')]:
  x= db['A'+suffix];q=np.concatenate([db['E'+suffix],db['V'+suffix]])
  for k,score in models(x,q,y).items():pred[name+'_'+k]=score.reshape(2,500,10).astype('f')
 mean=[];med=[]
 for w in range(10):
  sel=data['A'][y==w];center=sel.mean(0)
  mean.append(center);med.append(sel[((sel-center)**2).sum((1,2)).argmin()])
 g,t=compile_program()
 ix=np.array([[[r.permutation(500),r.permutation(500)]for j in range(128)]for _ in range(2)])
 # At the runtime boundary the trained reader has already consumed only E,V proposals. The numerical controls use the two other paths.
 yhat=pred['self_rbf']
 np.savez_compressed(f'raw/voiceReaders_{i}.npz',**pred)
 np.savez_compressed(f'models/say_{i}.npz',G=g,T=t,ix=ix,code=np.stack(med),mean=np.stack(mean),score=yhat)
 print(i,ix.shape,flush=True)
if __name__=='__main__':
 for i in range(6):run(i)
