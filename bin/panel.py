"""Keep each matched case together across arms. Each shard has its own persistent log."""
from pathlib import Path
from collections import defaultdict
import json,sys,os,time
import runbench as bench
from registry import R,P,read,save,sha
def group(r):
 part=r['id'].split('_')[0]
 return ('f1' if part=='command' else part,r['scene'],r['case'],r['index'])
def split(pool,n):
 groups=defaultdict(list)
 for j in read(P/f'{pool}_jobs.json'):
  groups[group(j)].append(j)
 return [[x for vs in list(groups.values())[k::n] for x in vs]for k in range(n)]
def path(pool,k):return R/f'bench_{pool}_s{k}.jsonl'
def lines(p):return [json.loads(x)for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def one(pool,n,k):
 planned=split(pool,n)[k]
 tag=f'_s{k}';file=path(pool,k)
 # Re-start only a whole condition if a worker stopped inside its paired block.
 old=lines(file);used={r['id']for r in old}
 assert len(used)==len(old)
 by=defaultdict(list)
 for j in planned:by[group(j)].append(j['id'])
 partial={key for key,v in by.items() if 0<len(used.intersection(v))<len(v)}
 if partial:
  backup=Path('archive')/(file.name+'.partial.'+str(time.time_ns()))
  file.replace(backup)
  with file.open('w')as f:
   for r in old:
    if group(r) not in partial:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 assert all(x['id'] in {j['id'] for j in planned} for x in old)
 bench.select=lambda *args,**kwargs:planned
 bench.run(pool,label=tag)
 rows=lines(file)
 assert len(rows)==len(planned) and {x['id'] for x in rows}=={x['id']for x in planned}
def merge(pool,n):
 rows=[j for k in range(n)for j in lines(path(pool,k))]
 by={x['id']:x for x in rows}
 jobs=read(P/f'{pool}_jobs.json')
 assert len(by)==len(rows)==len(jobs)
 groups=defaultdict(list)
 for j in jobs:
  x=by[j['id']]
  assert all(x[key]==v for key,v in j.items())
  groups[group(x)].append(x)
 out=defaultdict(list);summary=defaultdict(lambda:defaultdict(list));bad=[]
 for key,entries in groups.items():
  if len(set((x['sim']['initsha'],x['trace'][0]['frame'])for x in entries))!=1:bad.append(key)
  for x in entries:
   out[pool+('_clean' if key[0]=='clean' else '')].append(x)
   summary[key[0]][x['tag']].append(int(x['sim']['ordered']))
 for name,arr in out.items():
  f=R/f'bench_{name}.jsonl'
  f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in arr))
 counts={k:{tag:[sum(arr),len(arr)]for tag,arr in arms.items()}for k,arms in summary.items()}
 print(counts,'unpaired initial frames or states',len(bad))
 save(R/f'{pool}_bench_summary.json',dict(groups=counts,unpaired=bad))
 assert not bad,'Paired condition mismatch; preserve all observations for inspection.'
pool,n,k=sys.argv[1:];n=int(n)
if k=='merge':merge(pool,n)
else:one(pool,n,int(k))
