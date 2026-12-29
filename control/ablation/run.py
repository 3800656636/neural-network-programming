"""Cached CPU ablation, no training. Run under project root."""
import os,sys,io,csv,zipfile,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
kit=root/'control'
sys.path.insert(0,str(kit))
from thirty_complete import solve,partitions,parts,local
from thirty_closed import closed,covers
from support import separate
from word_source import texts,encode
get=lambda name:(kit/name).read_bytes().decode('utf-8-sig')
# Regenerate public candidate relations exactly as simulator.make; no scoring key to solvers.
def generate(s):
 order=np.random.default_rng(7077288+s).permutation(330)
 u=np.random.default_rng(72810063)
 G=(u.random((64,11,30)).argsort(2)<15).astype(np.int8)
 a=u.random((64,11,30)).argsort(2);b=u.random((64,11,30)).argsort(2)
 while (a==b).any():
  mask=(a==b).any(2)
  b[mask]=u.random((mask.sum(),30)).argsort(1)
 return encode(G,np.stack((a,b),2),order)
def scorekey(s):
 trans=list(csv.DictReader(io.StringIO(get('retrained/%s/translation.csv'%s))))
 order=np.random.default_rng(7077288+s).permutation(330)
 vocab=texts()[np.argsort(order)].tolist()
 return np.array([vocab.index(row['gold']) for row in trans])
def certain(h,G,T,use_closure,witness):
 # Prove per-word identifiability by forbidding one proposed value and searching
 # for an alternative valid assignment. Only test words on which first two agree.
 n=30
 tag,col,E=partitions(n,h)
 allow=covers(n,T) if use_closure else np.ones((1,len(G)),bool)
 jobs=[]
 for group,es in parts(n,E):
  cand,ids,sign=local(n,group,es,tag,col,G,T)
  same=allow[:,cand[:,ids]].all(2)
  jobs.append((cand,ids,[i+n for i in sign],same))
 jobs.sort(key=lambda x:(len(x[0]),-len(x[1])))
 valid=np.stack([x[-1].any(1)for x in jobs]).all(0)
 ref,other=witness
 fixed=ref==other
 unresolved=np.zeros(n,bool)
 q=np.full(n+tag.max()+1,-1,'i2')
 used=np.zeros(len(G),bool)
 def alt(i,dom,k):
  nonlocal calls
  if i==len(jobs):return q[:n].copy()
  calls+=1
  if calls>30000:raise TimeoutError()
  choice,ids,sig,same=jobs[i]
  pin=[a for a in sig if q[a]>=0];fresh=[a for a in sig if q[a]<0]
  ok=same[dom].any(0)&~used[choice[:,ids]].any(1)
  if k in ids:ok&=choice[:,k]!=ref[k]
  if pin:ok&=(choice[:,pin]==q[pin]).all(1)
  index=ids+fresh
  for j in np.flatnonzero(ok):
   v=choice[j]
   q[index]=v[index];used[v[ids]]=True
   try:x=alt(i+1,dom&same[:,j],k)
   finally:used[v[ids]]=False;q[index]=-1
   if x is not None:return x
  return None
 for k in range(n):
  if not fixed[k]:continue
  calls=0
  # Filter closure hypotheses before the search.
  cand,ids,_,same=next(job for job in jobs if k in job[1])
  dom=valid&same[:,cand[:,k]!=ref[k]].any(1)
  if not dom.any():continue
  try:x=alt(0,dom,k)
  except TimeoutError:
   fixed[k]=False;unresolved[k]=True;continue
  if x is not None:
   assert x[k]!=ref[k]
   fixed[x!=ref]=False
 return np.where(fixed,ref,-1),int(unresolved.sum())
def trial(h,g,t,closure=True):
 count,w=(closed if closure else solve)(30,h,g,t)
 if count==1:return w[0],w[0],count,0
 if count==2:
  cert,missing=certain(h,g,t,closure,w)
  return cert,w[0],count,missing
 return np.full(30,-1),np.full(30,-1),count,30
rows=[]
for s in range(6201,6209):
 G,T=generate(s)
 book={(i['panel'],i['mode']):i for i in json.loads(get('retrained/%s/queries.json'%s))}
 trials=[]
 for j in range(64):
  g,t=G[j],T[j]
  rng=np.random.default_rng([20261229,s,j])
  guess=rng.permutation(330)[:30]
  trials.append([j,'random',0,guess,guess,0,0])
  H=book[j,'clean']['history']
  R=book[j,'random40']['history']
  assert len(H)>=30 and all(h[:2]==[k,k] for k,h in enumerate(H[:30]))
  assert R==book[j,'random88']['history'][:40]
  baseline=trial(H[:30],g,t)
  trials.append([j,'static30',30,*baseline])
  for key,h,use in [('randomonly40',R,False),('closedrandom40',R,True)]:
   d=trial(h,g,t,use)
   if use:assert book[j,'random40']['found']==d[2]
   trials.append([j,key,len(h),*d])
  # Exact replay: the next stored state is exposed only after selecting its query.
  seen=np.eye(30,dtype=bool)
  for n in range(30,len(H)+1):
   c,w=closed(30,H[:n],g,t)
   if c==1:
    assert n==len(H)
    break
   assert c==2 and n<len(H)
   pair=separate(g,t,*w,seen)
   assert list(pair)==H[n][:2]
   seen[pair]=True
  trials.append([j,'active',n,w[0],w[0],c,0])
 # Score after all predictions for this model are complete.
 gold=scorekey(s)
 for j,method,num,pred,first,c,missing in trials:
  assert method=='random' or np.all((pred==-1)|(pred==gold))
  rows.append([s,j,method,num,int(sum(pred==gold)),int(np.all(pred==gold)),int(sum(first==gold)),int(np.all(first==gold)),int(c),missing])
 print('finished',s,flush=True)
with (out/'trials.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['model','panel','method','queries','correct','exact','first_correct','first_exact','solutions_capped_at_two','unresolved_timeout']);w.writerows(rows)
with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['method','correct','words','word_pct','exact','trials','exact_pct','mean_queries','first_word_pct','first_exact','timeout'])
 for m in dict.fromkeys(x[2] for x in rows):
  table=np.array([x[3:] for x in rows if x[2]==m])
  q,n,e,fn,fe,c,t=table.T
  row=[m,int(n.sum()),len(n)*30,n.mean()/30*100,int(e.sum()),len(e),e.mean()*100,q.mean(),fn.mean()/30*100,int(fe.sum()),int(t.sum())]
  print(*row,flush=True);w.writerow(row)
