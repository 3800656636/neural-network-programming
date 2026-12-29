from library import *
def tapes(c):
 z=np.tile(STOP,(len(c),8,1));z[:,:7][c!=255]=Voc[c[c!=255]]
 return z
def one(s):
 inputs=np.load('raw/F4_cases.npz')
 code=inputs['code'];L=inputs['lengths'];t=tapes(code)
 oracle=inputs['answer'];dropped=inputs['delete']
 db=sqlite3.connect('file:raw/programs.db?mode=ro',uri=True)
 for k,c in db.execute('select addr,code from programs'):
  assert code[k,:L[k]].tobytes()==c
 db.close()
 m=load_machine(s)
 starts=np.arange(96,dtype=int)
 saved={};summary=[]
 b=48
 for mode in ['fact']+(['joint'] if s==4101 else []):
  f=Path(f'raw/direct_{mode}_{s}.npz')
  if f.exists():continue
  logs=[];start=time.perf_counter()
  for i in range(0,len(t),b):
   chunk=t[i:i+b];st=np.tile(starts,len(chunk));tape=np.repeat(chunk,len(starts),axis=0)
   truth,ts=simulate(st,tape,16)
   pred=rollout(m,st,tape,mode)
   j=np.arange(len(st));valid=np.arange(len(truth))[:,None]<ts
   active=pred[np.minimum(np.arange(len(truth)),len(pred)-1)]
   good=((truth==active).all(2)|~valid).all(0)
   end=pred[-1,:,0]
   assert (truth[-1,:,0]==oracle[i:i+b].flatten()).all()
   stats=np.stack([good,end==truth[-1,:,0],ts,valid.sum(0),pred[-1,:,4]],1)
   logs.append(stats.reshape(len(chunk),96,-1).astype('uint8'))
   if (i//b)%32==0:print(s,mode,i,len(t),time.perf_counter()-start,flush=True)
  elapsed=time.perf_counter()-start
  result=np.concatenate(logs)
  assert len(result)==len(t)
  if mode=='fact':
   # Null transformation is a real STOP tick, not an assumption about the runtime.
   z=rollout(m,starts,np.tile(STOP,(len(starts),8,1)))
   assert z.shape==(1,96,5) and np.all(z[0,:,0]==starts) and z[0,:,4].all()
  atomicnp(f,stats=result,elapsed=elapsed)
  print(s,mode,'done',result[:,:,:2].mean((0,1)),elapsed,flush=True)
def save():
 base=np.load('raw/F4_cases.npz');lens=base['lengths']
 rows=[]
 for f in sorted(Path('raw').glob('direct_*.npz')):
  _,mode,s=f.stem.split('_');data=np.load(f);v=data['stats'];seconds=float(data['elapsed'])
  for l in [0,1,2,3,4,5,6,7]:
   arr=v if l==0 else v[lens==l]
   ok,fin,n,_,halt=np.moveaxis(arr,2,0)
   rows.append(dict(seed=s,model=mode,length=l,programs=len(arr),examples=fin.size,ticks=n.sum(),complete=ok.mean(),end=fin.mean(),completeAll=ok.all(1).mean(),endAll=fin.all(1).mean(),halted=halt.mean(),seconds=seconds))
 dump('summary/F4_direct.csv',rows)
if __name__=='__main__':
 for s in S:one(s)
 save()
