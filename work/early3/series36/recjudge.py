# Validation harness. The child runs in a temporary directory without simulator, reference tables, teacher or discovery scripts.
import tempfile,sys,subprocess,shutil,json,hashlib,time,os
from pathlib import Path
import numpy as np
from relate import dump,agg
programs=dict(primary=[0]*8,flip=[1],reverse=[2],both=[3],adopt=[4],bothFast=[5],exclusive=[6],inverted=[7],off=[8]*8,wrongLink=[0],self=[0],swap=[0,6,3,5,1,2,4,0],rollback=[0,8,8,8,0,8,8,8])
def testset(s,n):
 r=np.random.default_rng(66491722+s)
 x=r.integers(8,size=(n,4));prev=(x-r.choice([-2,-1,1,2],size=(n,4)))%8
 return dict(identity=r.random((n,4)).argsort(1),prior=prev,current=x,order=list(programs),**programs)
def step(prev,now,op):
 v=(now-prev+4)%8-4;f=np.abs(v)==2;g=np.roll(f,-1,1)
 if op==0:m=g
 elif op in (1,2,3):m=np.ones_like(f)
 elif op==4 or op==6:m=f^g
 elif op==5:m=f&g
 elif op==8:m=np.zeros_like(f)
 else:raise ValueError(op)
 new=(3-np.abs(v))*np.sign(v)
 if op==2:new=-v
 elif op not in [1,4]:new=-new
 return (now+np.where(m,new,v))%8,m,f
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def execute(name,s,k):
 f=Path(f'models/exe_{name}_{s}_{k}.pt')
 inp=testset(s,4096);out=Path(f'raw/executed_{name}_{s}_{k}.npz')
 if not out.exists():
  with tempfile.TemporaryDirectory() as folder:
   d=Path(folder)
   np.savez_compressed(d/'test.npz',**inp)
   shutil.copyfile(f,d/'model.pt');shutil.copyfile('recexec.py',d/'recexec.py')
   info={p.name:digest(p)for p in d.iterdir()};t=time.perf_counter()
   subprocess.run([sys.executable,'-I','-B','recexec.py'],cwd=d,check=True)
   assert all(digest(d/key)==v for key,v in info.items())
   shutil.copyfile(d/'output.npz',out)
   out.with_suffix('.json').write_text(json.dumps(dict(files=info,runtime=time.perf_counter()-t,out=digest(out)),indent=2))
 res=np.load(out);rows=[]
 for label,tape in programs.items():
  if label+'_seq' not in res:continue
  received=res[label+'_seq'];reads=res[label+'_read']
  base=res[label+'_first'][:,:,1].astype(int)
  x=inp['prior'];y=inp['current'];score=[];velocity=[]
  for it,(a,z,read) in enumerate(zip(tape,received,reads)):
   u,m,q=step(x,y,0 if label in ['off','inverted','wrongLink','self'] else a)
   score.append((z==u).all(1));velocity.append(read==q)
   if it==0:
    applicable=m.any(1);undisturbed=np.mean(((base==z)|m).all(1))
    offmatch=np.mean((z==base).all(1))
   x,y=y,u
  hit=np.stack(score);all_ok=hit.all(0)
  active=all_ok[applicable].mean()if applicable.any()else -1
  rows.append(dict(model=name,seed=s,k=k,mode=label,n=len(x),L=len(tape),first=hit[0].mean(),whole=all_ok.mean(),nonempty=active,other=undisturbed,original=offmatch,speed=velocity[0].mean(),speedTrajectory=np.stack(velocity).mean(),baseSide=(base==received[0]).mean()))
 return rows
def main():
 rows=[]
 for s in range(4521,4526):
  for name in ['replace','full']:
   for k in (4096,32,128,256):
    if not Path(f'models/exe_{name}_{s}_{k}.pt').exists():continue
    data=execute(name,s,k);rows+=data
    print(s,name,k,'main',round(data[0]['first'],4),round(data[0]['whole'],4),flush=True)
    dump('summary/B3_frozen_seed.csv',rows)
    result=agg(rows,['model','k','mode'],list(rows[0])[4:])
    for r in result:
     u=[v['whole']for v in rows if all(v[j]==r[j]for j in ('model','k','mode'))]
     r.update(minWhole=min(u),maxWhole=max(u))
    dump('summary/B3_frozen.csv',result)
if __name__=='__main__':main()

