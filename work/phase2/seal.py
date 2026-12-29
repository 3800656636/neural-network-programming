from pathlib import Path
import hashlib,subprocess,sys,os,json,time,zipfile
import numpy as np
from prepare import data
from library import Tip,Program,torch
torch.set_num_threads(4)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def save(f,x):f.write_text(json.dumps(x,indent=2,ensure_ascii=False))
out=Path('out')
ds='sound vision finance cross_audio cross_finance cross_motion'.split()
def audit():
 records={}
 for name in ds:
  f=out/name
  for k,h in read(f/'locked.json').items():
   assert sha(Path('search.py') if k=='source' else f/k)==h,k
  rl=read(f/'relations_lock.json')
  assert rl==dict(code=sha(Path('relations.py')),predictions=sha(f/'relations_predictions.npz'),bindings=sha(f/'relations_bindings.json'))
  d=data(name)
  assert np.array_equal(d['truth']['program'],np.load(f/'audit.npz')['program'])
  np.save(f/'test.npy',d['test'])
  q=Program(name)
  yp=np.concatenate([np.array(list(q(a).values())).T for a in np.array_split(d['test'],30)])
  golden=np.load(f/'predictions.npz')['extracted']>0
  diff=int(np.count_nonzero(yp!=golden))
  assert diff==0,(name,diff)
  def check(arm,mat):
   y=np.load(f/'audit.npz')['program'].astype(bool)
   call=mat[:,-1]>0
   assert len(y)==arm['n'] and int((y==call).sum())==arm['correct']
   assert np.isfinite(mat).all()
   assert np.all(call==((mat[:,0]>0)&(mat[:,1]>0)))
   assert abs(.5*(call[y].mean()+(~call[~y]).mean())-arm['ba'])<1e-7
  r={}
  for prefix in ['','relations_']:
   score=read(f/(prefix+'summary.json'));pred=np.load(f/(prefix+'predictions.npz'))
   for a,s in score.items():
    check(s['program'],pred[a]);r[prefix+a]=s['program']['ba']
  if name.startswith('cross_'):assert q.names==['periodic','break']
  records[name]=dict(count=len(yp),runtime_mismatches=diff,program=q.names,balanced_accuracy=r)
  print(name,'independent replay',len(yp),diff,flush=True)
 f=out/'physics'
 for file,key,tag in [('design.npz','design_sha256','design'),('will_tip.pt','standalone_sha256','discovery'),('forecast.pt','weights_sha256','discovery'),('predictions.npz','sha256','predictions')]:
  assert read(f/(tag+'.json'))[key]==sha(f/file)
  assert read(f/(tag+'.json'))['script_sha256']==sha(Path('physics.py'))
 des=np.load(f/'design.npz');b=des['body'];t=Tip()
 pred=np.load(f/'predictions.npz')
 pair=np.column_stack([b.repeat(2,0),(b[:,0,None]*9.81*des['pair']).ravel()])
 assert np.array_equal(t(pair),pred['native'])
 est=t.critical_force(b)
 assert np.allclose(est,pred['native_ratio']*9.81*b[:,0])
 ref=np.load(f/'audit.npz')
 assert (t(pair)==ref['tipped']).sum()==read(f/'summary.json')['methods']['native']['counterfactual']['correct']
 records['physics']=dict(count=len(pair),critical_forces=len(est),runtime_mismatches=0)
 save(out/'replay.json',records)
 print('verified physics',len(pair),len(est),flush=True)
def bundle():
 req=['dino','aishell','mvtec','vision','sound','train','cross','lex','search','physics','relations']
 for k in req:
  x=Path(k+'.log').read_text()
  assert 'Traceback' not in x and 'Error:' not in x,k
 save(out/'environment.json',dict(gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv']).decode().strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,dino=sha(Path('data/dino.pth')),lexicon=sha(Path('data/lex/model.safetensors')),time=time.strftime('%F %T %Z')))
 files=[p for p in out.rglob('*')if p.is_file()]+[p for p in Path('.').glob('*.py')]+[Path('findata.npz')]+[Path(k+'.log')for k in req]+[Path('relations_first.log')]
 if Path('RUN.md').exists():files.append(Path('RUN.md'))
 manifest={str(f):sha(f)for f in files}
 save(Path('files.json'),manifest)
 with zipfile.ZipFile('bundle.part','w',zipfile.ZIP_DEFLATED,compresslevel=1)as z:
  for f in files+[Path('files.json')]:
   z.write(f,compress_type=zipfile.ZIP_STORED if f.suffix=='.npy'else zipfile.ZIP_DEFLATED)
 dest=Path('phase2-results.zip')
 Path('bundle.part').replace(dest)
 with zipfile.ZipFile(dest)as z:assert z.testzip() is None
 save(Path('ready.tmp'),dict(files=len(files),size=dest.stat().st_size,sha256=sha(dest),verified=True))
 Path('ready.tmp').replace('ready.json')
 print('ready',read(Path('ready.json')),flush=True)
if __name__=='__main__':
 audit()
 bundle()
