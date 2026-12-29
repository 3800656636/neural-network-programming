"""Pre-outcome check. Replace whole incomplete controls, never select by task success."""
import json,datetime,sys,time
from pathlib import Path
from board import found,paired_sets,bare,lines,P,R,read,sha
def pid(q):return (bare(q),q['scene'],q['case'],q['index'])
def issues(rows):
 w=paired_sets(rows)[1]['health']
 return {tuple(k) for name,k in w if name in ('initial','renderer','firstframes','approach')}
def fix(full):
 items=found('plus',full)[0];bad=issues(items)
 print('paired audit',sorted(bad),flush=True)
 if not bad:return
 assert all(v[0]in ['repeat','supp'] for v in bad)
 original=R/'bench_plus.jsonl'
 archive=Path('archive');parsed={x['id']:x for x in read(P/'plus_jobs.json')}
 from execute3 import Machine,Client,run_episode
 from design import verify
 lock=verify()
 agent=Machine();repl={}
 for key in sorted(bad):
  rows=[x for x in items if pid(x)==key]
  assert len(rows)==(2 if key[0]=='repeat' else 5)
  checkpoint=archive/('isolate_'+rows[0]['id']+'.json')
  if checkpoint.exists():
   pair=read(checkpoint)
   assert {x['id']for x in pair}=={x['id']for x in rows} and all(x['lock']==lock for x in pair)
  else:
   pair=[]
   for row in rows:
    j=parsed[row['id']]
    client=Client(True)
    try:v=run_episode(agent,client,j)
    finally:client.close()
    v.update(lock=lock,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    pair.append(v)
   agent.verify()
   print(key,[q['trace'][0]['frame'][:9]for q in pair],flush=True)
   assert not issues(pair),key
   save(checkpoint,pair)
  assert not issues(pair)
  repl.update({x['id']:x for x in pair})
  if not full:break
 if not full:return
 assert not issues([repl.get(q['id'],q)for q in items])
 backup=archive/'plus_before_input_audit.jsonl'
 if not backup.exists():backup.write_bytes(original.read_bytes())
 assert backup.read_bytes()==original.read_bytes()
 new=original.with_suffix('.verified')
 with new.open('w')as f:
  for q in lines(original):f.write(json.dumps(repl.get(q['id'],q),ensure_ascii=False,allow_nan=False)+'\n')
 assert len(lines(new))==2893
 save(archive/'isolated_pairs.json',dict(reason='First-frame or approach RGB mismatch inside same-state comparisons. Relaunch identical fresh simulator per arm for affected full sets. Selection ignores outcomes.',ids=sorted(repl)))
 new.replace(original)
 assert not issues(found('plus',True)[0])
if __name__=='__main__':fix('full'in sys.argv)
