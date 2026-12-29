from world import *
def collect(key):
 assert key in ['cup','pan','stove','bowl','close']
 e=Trial(key);dest=D/'cal';dest.mkdir(exist_ok=True)
 try:
  t=time.time()
  for i in range(45):
   if (dest/f'{key}{i}.npz').exists():continue
   e.reset(i,'demo')
   f=[];w=[]
   for j in range(10):
    e.step(np.array([0.,0.,0.,0.,0.,0.,-1.]))
    if j%4 in (0,1):f.append(e.rgb());w.append(e.rgb('robot0_eye_in_hand'))
   np.savez_compressed(dest/f'{key}{i}.npz',f=f,w=w)
   if i%10==0: print(key,i,round(time.time()-t,1),flush=True)
 finally:e.close()
if __name__=='__main__':
 for k in sys.argv[1:]:collect(k)
