from library import *
import synth
def run():
 x,y,gt,truth=synth.case()
 z=np.load('raw/F3_active.npz')
 pred=z['clean_active_c'][:,5]
 # Store only critical instructions as emitted bytes. Test data not serialized in this artifact.
 dest=Path('models/F3_512.bin');dest.write_bytes(pred.astype('uint8').tobytes())
 tape=np.frombuffer(dest.read_bytes(),dtype='uint8').reshape(-1,4)
 n=len(tape);assert n==512
 rows=[];audit={}
 def panel(c):return np.repeat(makecode(c),96,axis=0)
 for s in S:
  m=load_machine(s);stats=[]
  for i in range(0,n,32):
   st=np.tile(A.astype(int),32);sl=slice(i,i+32)
   p=panel(tape[sl])
   pred=rollout(m,st,p)
   check,t=simulate(st,p,16);other,ts=simulate(st,panel(truth[sl]),16)
   valid=np.arange(len(check))[:,None]<t
   assert np.all(check[valid]==pred[valid])
   # Identical endpoint does not imply identical source trace or duration.
   same=t==ts
   l=min(len(other),len(pred))
   same&=((pred[:l]==other[:l]).all(2)|~valid[:l]).all(0)
   status=np.stack([pred[-1,:,0]==gt[sl].reshape(-1),same,t==ts],1)
   stats.append(status.reshape(32,96,-1))
  r=np.concatenate(stats)
  audit[str(s)]=r
  a,b,c=r.all(1).mean(0)
  rows.append(dict(seed=s,targets=n,statesPer=96,programBytes=dest.stat().st_size,sameCode=(truth==tape).all(1).mean(),sameFunction=a,sameTrace=b,sameClock=c))
 dump('summary/F3_compiled.csv',rows);atomicnp('raw/F3_compiled.npz',**audit);print(rows[0])
if __name__=='__main__':run()
