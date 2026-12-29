# Program storage, switching, rollback and effective coverage. The database stores no target labels or predicted answers.
import numpy as np
from pathlib import Path
import time,sqlite3,csv
def dump(f,a):
 with open(f,'w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
NS=96;states=np.arange(NS,dtype=np.uint8)
def calc(T,C):
 state=np.broadcast_to(states,(len(C),NS))
 for j in range(C.shape[1]):state=T[C[:,j,None],state]
 return state
def act(T,c):
 return calc(T,np.frombuffer(c,'uint8')[None])[0] if c else states
def samples(T):
 rng=np.random.default_rng(66062)
 picked={states.tobytes()};pool=[]
 per=[16,84,400,1500,2250,2750,3000]
 for L,n in enumerate(per,1):
  z=np.arange(16,dtype=np.uint8)[:,None] if L==1 else rng.integers(16,size=(45000,L),dtype='uint8')
  y=calc(T,z)
  done=0
  for c,yy in zip(z,y):
   key=yy.tobytes()
   if key not in picked:
    pool.append((L,c.tobytes(),yy.copy()))
    picked.add(key);done+=1
    if done>=n:break
  if done!=n:raise AssertionError((L,done))
 return pool
def dbopen(dest):
 d=sqlite3.connect(dest)
 d.execute("create table if not exists programs (addr integer primary key, code blob not null)")
 d.execute("delete from programs");d.commit()
 d.execute('vacuum')
 return d
def get(db,k):
 r=db.execute('select code from programs where addr=?',(int(k),)).fetchone()
 return r[0] if r is not None else None
def run():
 z=np.load('data/frozen_library.npz');M=z['machines'];ref=z['simulator']
 pool=samples(ref);N=len(pool);assert N==10000
 rng=np.random.default_rng(1606)
 order=rng.permutation(N);pool=[pool[j]for j in order]
 codes=[k for _,k,_ in pool];oracle=np.array([y for _,_,y in pool])
 lens=np.array([l for l,_,_ in pool])
 # Keep a stable set of identities. Library growth never reuses addresses.
 dest=Path('raw/programs.db');d=dbopen(dest);prev=0;rows=[]
 for size in [10,100,1000,10000]:
  t=time.perf_counter()
  d.executemany('insert into programs(addr,code) values(?,?)',[(k,codes[k])for k in range(prev,size)])
  d.commit();t1=time.perf_counter()
  seq=rng.permutation(size)
  retrieved=[get(d,k)for k in seq]
  t2=time.perf_counter()
  assert all(g==codes[k]for k,g in zip(seq,retrieved))
  keep=[get(d,k)for k in range(prev)]
  assert keep==codes[:prev]
  for s,T in enumerate(M):
   t0=time.perf_counter()
   # Every test immediately follows a different randomly chosen program. Fresh counter and state at entry.
   outcomes=np.array([act(T,c)for c in retrieved])
   dt=(time.perf_counter()-t0)*1e6/size
   ok=(outcomes==oracle[seq]);allpass=ok.all(1)
   prior=seq<prev
   rows.append(dict(seed=s+4101,n=size,nOld=prev,nadd=size-prev,bytes=sum(map(len,codes[:size])),dbSize=dest.stat().st_size,usRecord=(t1-t)*1e6/(size-prev),usLookup=(t2-t1)*1e6/size,usAllStates=dt,old=float(allpass[prior].mean()) if prev else '',new=float(allpass[~prior].mean()),changed=float(allpass[1:].mean()),total=ok.mean(),functional=allpass.sum(),minL=lens[:size].min(),maxL=lens[:size].max()))
  prev=size
 # Remove 10%, address by address. Uninstalled programs use the null transformation. Test all survivors and roll back.
 ids=rng.choice(N,N//10,False);out=[]
 for op in ['delete','restore']:
  if op=='delete':d.executemany('delete from programs where addr=?',[(int(k),)for k in ids])
  else:d.executemany('insert into programs values(?,?)',[(int(k),codes[k])for k in ids])
  d.commit();read=[get(d,k)for k in range(N)];mask=np.isin(np.arange(N),ids)
  for s,T in enumerate(M):
   result=np.array([act(T,c)for c in read]);target=oracle.copy()
   if op=='delete':target[mask]=states
   correct=(result==target).all(1)
   out.append(dict(seed=s+4101,action=op,affected=mask.sum(),restored=correct[mask].mean(),other=correct[~mask].mean(),affectedCoverage=np.mean((result[mask]==oracle[mask]).all(1)),allCoverage=(result==oracle).all(1).mean()))
 assert d.execute('pragma integrity_check').fetchone()[0]=='ok'
 d.close()
 dump('summary/F4.csv',rows);dump('summary/F4_restore.csv',out)
 target=np.full((N,7),255,dtype='uint8')
 for j,x in enumerate(codes):target[j,:len(x)]=np.frombuffer(x,'uint8')
 np.savez_compressed('raw/F4_cases.npz',code=target,lengths=lens,answer=oracle,delete=ids)
 print(*rows[::3],*out[::3],sep='\n')
if __name__=='__main__':run()
