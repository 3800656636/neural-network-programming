"""Same held-out observations for a freshly retrained network, no selection by outcome."""
import hashlib,json,os,sys,subprocess,shutil
from pathlib import Path
base=Path(os.environ['NN'])
os.chdir(base/'replica')
src=base/'work/phase1/final'
dst=Path('final')
os.environ['PYTHONPATH']=':'.join(str(Path.cwd()/p)for p in ['final','vjepa2','.','lab'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text())
def run(file,*args):
 subprocess.run([sys.executable,'-B','-u','final/'+file,*args],check=True)
run('orient.py','cup')
rule=js(dst/'record/discover_cup.json')
print('Independent discovery',rule['roles']['gate'],flush=True)
# The archived test specifically addresses position 91. Only use that test if
# the new discovery procedure independently selected the same position.
if rule['roles']['gate']['at']!=[91]:
 print('Incompatible location. Do not substitute the original site.')
 sys.exit(2)
old=js(src/'plan/lock_grip.json')
for k in ['model/paths.json','plan/grip.md']:shutil.copyfile(src/k,dst/k)
assert all(sha(src/f)==x for f,x in old.items())
assert sha(src/'grip_confirm.py')==sha(dst/'grip_confirm.py')
spec={f:sha(dst/f) for f in old}
changed=sorted(k for k in spec if spec[k]!=old[k])
print('Changed inputs',changed,flush=True)
assert set(changed)=={'model/tri.pt','model/hold_cup.pt','model/orientation_cup.json'}
spec['grip_confirm.py']=sha(dst/'grip_confirm.py')
spec['record/discover_cup.json']=sha(dst/'record/discover_cup.json')
p=dst/'plan/lock_grip.json'
if p.exists():assert js(p)==spec
else:p.write_text(json.dumps(spec,indent=1))
protected=dst/'record/protected'
if not protected.exists():protected.symlink_to(src/'record/protected',target_is_directory=True)
for k in ['cup','pan']:
 run('grip_confirm.py',k)
 file=Path('record/confirm_'+k+'.json')
 a,b=js(src/file),js(dst/file)
 assert a['ids']==b['ids'] and a['labels']==b['labels']
 for d in [a,b]:
  print(k,d['metrics']['gate05'],{m:v['count']for m,v in d['causal']['1x1'].items()},flush=True)
