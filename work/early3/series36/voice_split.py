"""FSDD evaluation partitions. Export only shuffled feature arrays for the pretraining step."""
from stats36 import *
def split():
 d=dict(np.load('data/speech.npz'))
 for fold in range(6):
  r=np.random.default_rng(5511121+fold)
  te=d['speaker']==fold;it=d['instance']
  A,R,E,V=[r.permutation(np.where(m)[0])for m in [~te&(it<30),~te&(it>=30)&(it<40),~te&(it>=40),te]]
  tr=r.permutation(np.r_[A,R])
  assert [len(x)for x in [tr,A,R,E,V]]==[2000,1500,500,500,500] and len(set(tr)&set(E))==len(set(tr)&set(V))==0
  np.save(f'data/voiceTrain_{fold}.npy',d['mel'][tr])
  np.savez_compressed(f'data/voiceArrays_{fold}.npz',A=d['mel'][A],R=d['mel'][R],E=d['mel'][E],V=d['mel'][V])
  np.savez_compressed(f'data/voiceGrader_{fold}.npz',A=d['target'][A],R=d['target'][R],E=d['target'][E],V=d['target'][V],training=tr,origin=np.r_[A,R,E,V])
  print(fold,flush=True)
if __name__=='__main__':split()
