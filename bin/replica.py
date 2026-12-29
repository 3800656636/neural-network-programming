"""Separate fresh pretraining and discovery. Never use new weights with old addresses."""
import os,sys,shutil,subprocess
from pathlib import Path
base=Path(os.environ['NN'])
src=base/'work/phase1'
dst=base/'replica'
dst.mkdir(exist_ok=True)
for d in ['runs','final/record','final/model','weights','final/plan']:
 (dst/d).mkdir(exist_ok=True,parents=True)
for p in ['data','lab','final/data','vjepa2']:
 if not (dst/p).exists():(dst/p).symlink_to(src/p,target_is_directory=True)
for f in [*src.glob('*.py'),*(src/'final').glob('*.py'),*(src/'runs').glob('truth*.npz')]:
 shutil.copyfile(f,dst/f.relative_to(src))
os.chdir(dst)
os.environ['PYTHONPATH']=':'.join(str(dst/p)for p in ['final','vjepa2','.','lab'])
for name,opts in [('train.py',[]),('extend_nsm.py',[]),('tree.py',[]),('profile_tree.py',[]),('tree_cut.py',[]),('exchange.py',[]),('final/base.py',['tri']),('final/holding.py',['cup'])]:
 done=dst/(Path(name).stem+'.done')
 if done.exists():continue
 subprocess.run([sys.executable,'-B','-u',name,*opts],check=True)
 done.touch()
subprocess.run([sys.executable,'-B','-u',str(base/'bin/repcheck.py')],check=True)
