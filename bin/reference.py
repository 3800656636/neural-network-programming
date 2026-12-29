"""Same-host, post hoc reference panel. Keep the original flow writers, replace only rendering backend.
All 100 native main cases and 313 official main cases are included independent of previous outcomes.
This panel has its own locks, logs, and outcomes. It never changes a primary record.
"""
import json,os,sys,hashlib,shutil,subprocess as sp,itertools
from pathlib import Path
base=Path(os.environ['NN'])
src=base/'work/phase1'
main=base/'robot'
ref=base/'flow-reference'
os.environ['PYTHONPATH']=':'.join(str(ref/p) for p in ['final','vjepa2','.','lab'])
os.environ['NUMBA_CACHE_DIR']=str(base/'tmp/numba')
def load(p):return json.loads(p.read_text())
def save(p,s):
 if p.exists():assert load(p)==s
 else:p.write_text(json.dumps(s,ensure_ascii=False,indent=1))
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def select(pool):
 name='official_'if pool=='plus'else 'f1_'
 q=load(main/f'final/plan/{pool}_jobs.json')
 j=[v for v in q if v['id'].startswith(name) and v['tag']=='main']
 assert len(j)==(313 if pool=='plus'else 100)
 return j
def setup():
 for d in ['.','lab','lab/record','final','final/record','final/plan','final/asset','final/trials','sim/Scripts']:
  (ref/d).mkdir(parents=True,exist_ok=True)
 if not (ref/'final/plan/lock_main.json').exists():
  for d in ['.','lab','final']:
   for p in (src/d).glob('*.py'):shutil.copyfile(p,ref/d/p.name)
  for f in ['final/world.py','draw_once.py','sim/Scripts/python.exe','hf.json']:
   shutil.copy2(main/f,ref/f)
  for p in (src/'final/plan').iterdir():
   if p.is_file()and not p.name.startswith('lock_'):shutil.copyfile(p,ref/'final/plan'/p.name)
  for d in ['weights','lab/memory','lab/source','vjepa2','LIBERO-master','data','final/data','final/lp','final/model']:
   if not (ref/d).is_symlink():(ref/d).symlink_to(src/d,target_is_directory=True)
 old=load(src/'final/plan/lock_main.json')
 assert all(sha(src/f)==h for f,h in old.items())
 check={f:sha(ref/f)for f in old}
 assert [k for k in old if old[k]!=check[k]]==['final/world.py']
 for f in ['draw_once.py','sim/Scripts/python.exe','final/runbench.py']:check[f]=sha(ref/f)
 check['../bin/reference.py']=sha(Path(__file__))
 for f in check:
  if f in ['lab/bank.py','lab/compile2.py','final/wordflow.py','final/model/writer.pt','lab/memory/refine_A.pt']:continue
  assert check[f]==sha(main/f),f
 save(ref/'final/plan/lock_main.json',check)
 save(ref/'final/plan/protocol.json',{'native':select('native'),'plus':select('plus'),'original_lock':sha(src/'final/plan/lock_main.json'),'primary_lock':sha(main/'final/plan/lock_main.json'),'comparison':'All original-writer main cases, identical rendering code and deployment platform. Added after observing primary counts. Report mismatch counts, no outcome selection.'})
 print('locked on',sha(ref/'final/plan/lock_main.json'),flush=True)
def worker(index):
 os.chdir(ref)
 import runbench as bench
 for pool in ['native','plus']:
  plan=select(pool)[index::4]
  bench.select=lambda *args,**kwargs:plan
  bench.run(pool,label=f'_old{index}')
  done=rows(ref/f'final/record/bench_{pool}_old{index}.jsonl')
  assert len(done)==len(plan) and {r['id']for r in done}=={j['id']for j in plan}
def compare():
 summary={}
 for pool in ['native','plus']:
  plan=select(pool);selected={x['id'] for x in plan}
  def panel(folder,pattern,fingerprint):
   a=[r for f in sorted((folder/'final/record').glob(pattern))for r in rows(f)if r['id']in selected]
   assert len(a)==len(selected) and all(r['lock']==fingerprint for r in a)
   by={r['id']:r for r in a}
   assert set(by)==selected
   for x in plan:
    assert all(by[x['id']][k]==v for k,v in x.items())
   return by
  p=panel(main,f'bench_{pool}_s*.jsonl',sha(main/'final/plan/lock_main.json'))
  q=panel(ref,f'bench_{pool}_old*.jsonl',sha(ref/'final/plan/lock_main.json'))
  compare=[]
  for item in plan:
   k=item['id'];a=p[k];b=q[k]
   choice=lambda x:[u['choice']for u in x['trace']]
   compare.append(dict(id=k,scene=a['scene'],state=a['sim']['initsha']==b['sim']['initsha'],frame=a['trace'][0]['frame']==b['trace'][0]['frame'],same_choices=choice(a)==choice(b),simple=int(a['sim']['ordered']),flow=int(b['sim']['ordered'])))
  s=dict(n=len(compare),**{name:sum(t[name] for t in compare) for name in ['simple','flow','state','frame','same_choices']})
  for label,test in [('wins',lambda v:v['simple']>v['flow']),('losses',lambda v:v['simple']<v['flow'])]:
   s[label]=sum(test(r)for r in compare)
  print(pool,s,flush=True)
  summary[pool]=s
  save(ref/f'final/record/{pool}_comparison.json',compare)
 save(ref/'final/record/summary.json',summary)
if __name__=='__main__':
 if len(sys.argv)>1:worker(int(sys.argv[1]))
 else:
  setup()
  logs=[open(base/f'logs/old{i}.log','a') for i in range(4)]
  tasks=[sp.Popen([sys.executable,'-u',str(Path(__file__).resolve()),str(i)],stdout=logs[i],stderr=sp.STDOUT)for i in range(4)]
  codes=[p.wait()for p in tasks]
  assert not any(codes),codes
  compare()
