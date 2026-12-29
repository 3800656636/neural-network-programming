"""Append-only paired simulator runner. Resume by verified job id. Never alter a recorded outcome."""
from execute3 import *
from design import verify
import argparse,traceback,datetime
def part(x):return x['id'].split('_')[0]
def complete(p,lk):
 if not p.exists():return set()
 z=set()
 for line in p.open(encoding='utf8'):
  if not line.strip():continue
  a=json.loads(line)
  assert a['lock']==lk and a['id']not in z
  z.add(a['id'])
 return z
def select(pool,parts,tags,subset=None):
 jobs=read(P/f'{pool}_jobs.json')
 jobs=[j for j in jobs if (not parts or part(j)in parts) and (not tags or j['tag']in tags)]
 if subset:jobs=[j for j in jobs if j['scene']in subset]
 return jobs
def run(pool,parts='',tags='',subset='',start=0,stride=1,limit=None,label='',fast=False):
 lock=verify();items=select(pool,parts.split(),tags.split(),subset.split())
 path=R/f'bench_{pool}{label}.jsonl'
 done=complete(path,lock);beg=time.time();errors=[]
 jobs=[j for i,j in enumerate(items)if i%stride==start and j['id'] not in done][:limit]
 print('running',pool,parts,tags,subset,len(jobs),'done',len(done),'fingerprint',lock,flush=True)
 if not jobs:return
 machine=Machine(tuple(set(q['key']for q in jobs)))
 sim=None;lp=pool=='plus'
 success=Counter();cnt=Counter()
 try:
  with path.open('a',encoding='utf8')as out:
   for j,item in enumerate(jobs):
    if j%100==0:machine.verify()
    if lp and j and j%140==0 and sim is not None:sim.close();sim=None
    for attempt in range(2):
     try:
      if sim is None:sim=Client(lp)
      r=run_episode(machine,sim,item)
      r.update(lock=lock,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
      out.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');out.flush()
      success[r['tag']]+=int(r['sim']['ordered']);cnt[r['tag']]+=1
      if j<4 or (j+1)%10==0 or j==len(jobs)-1:
       print(j+1,'/',len(jobs),r['id'],r['sim']['steps'],r['sim']['ordered'],{v:[success[v],n]for v,n in cnt.items()},'s',round(time.time()-beg,1),flush=True)
      break
     except Exception as exc:
      report=dict(job=item,error=traceback.format_exc(),attempt=attempt)
      print('ERROR',item['id'],report['error'][-420:],flush=True)
      with (R/f'failure_{pool}{label}.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(report)+'\n')
      if sim is not None:sim.close();sim=None
      if attempt:errors.append(item['id'])
    if len(errors)>6:raise RuntimeError(errors)
 finally:
  if sim:sim.close()
  machine.verify()
 print('complete',len(jobs),'infra missing',errors,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('pool',choices=['native','plus'])
 for k in ['parts','tags','subset','label']:a.add_argument('--'+k,default='')
 for k,n in [('start',0),('stride',1),('limit',None)]:a.add_argument('--'+k,type=int,default=n)
 run(**vars(a.parse_args()))
