"""Reconstruct missing snapshots from the logged calls. Never adds new observations to the statistics."""
from pathlib import Path
import numpy as np,sys,json,os,tempfile,subprocess,hashlib
S=Path('lab/trials')
def replay(tag,ref):
 idx=ref['i'];key=ref['key'];target=S/tag/f'{idx}.npz'
 if target.exists():return
 env=os.environ.copy();env['PYTHONPATH']=str(Path.cwd());env['OPENBLAS_NUM_THREADS']='1'
 with tempfile.TemporaryDirectory(dir='lab/trials')as tmp:
  root=Path(tmp).absolute()
  child=subprocess.Popen([sys.executable,'-B','lab/runtime_mix.py',str(root),key],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',errors='replace')
  def send(**msg):
   print(json.dumps(msg),file=child.stdin,flush=True)
   for s in child.stdout:
    if s.startswith('@@'):return json.loads(s[2:])
   raise RuntimeError('simulator failed')
  try:
   send(op='reset',index=idx,pool='official',view=ref['view'],show=True)
   for old in ref['steps']:
    frames=np.load(root/'input.npy')
    assert hashlib.sha256(frames.tobytes()).hexdigest()==old['frame_sha'], (idx,'missing identity of start or intermediate observation')
    result=send(op='call',option=old['option'],offset=old['shift'],ratio=old.get('ratio',0.),aux=old.get('aux',2))
    assert result['length']==old['length']
   outcome=send(op='score')
   assert outcome==ref['result'],(outcome,ref['result'])
   frames=np.load(root/'snaps.npy')
   target.parent.mkdir(exist_ok=True)
   np.savez_compressed(target,images=frames,verified_replay=True)
   print('verified',tag,idx,len(frames),flush=True)
  finally:
   child.stdin.close();child.wait(timeout=18)
if __name__=='__main__':
 for tag in ('M_cut','M_B'):
  for r in [json.loads(s)for s in (S/(tag+'.jsonl')).read_text(encoding='utf8').splitlines()]:
   if r['i']in [58,59]:replay(tag,r)
