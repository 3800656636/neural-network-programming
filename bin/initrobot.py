"""Create a NEW versioned working tree. Keep uploaded inputs and old locks unmodified."""
import os,sys,shutil,json,hashlib
from pathlib import Path
base=Path(os.environ['NN'])
src=base/'work/phase1'
dest=base/'robot'
dest.mkdir(exist_ok=True)
os.chdir(dest)
def copy(p):
 q=src/p
 if q.is_file():
  p.parent.mkdir(exist_ok=True,parents=True)
  shutil.copyfile(q,p)
for folder in ['.','lab','final']:
 for p in (src/folder).glob('*.py'):copy(p.relative_to(src))
for folder in ['weights','final/model','final/plan','lab/memory']:
 shutil.copytree(src/folder,folder,dirs_exist_ok=True)
for d in ['runs','final/asset','final/trials','final/record','lab/record','data','sim/Scripts','lab/source','original_locks','archive','logs']:
 Path(d).mkdir(parents=True,exist_ok=True)
for folder in ['vjepa2','LIBERO-master','final/lp','final/data','lab/source/blind','final/record/protected']:
 p=Path(folder)
 if not p.is_symlink():p.symlink_to(src/folder,target_is_directory=True)
for task in ['cup','pan','stove','bowl','close','combo']:
 p=Path(f'data/{task}_z')
 if not p.is_symlink():p.symlink_to(src/p,target_is_directory=True)
for p in ['final/record/basket_split.json','hf.json']:
 assert (src/p).exists(),p
 copy(Path(p))
for file in (src/'runs').glob('truth_*.npz'):copy(file.relative_to(src))
for file in Path('final/plan').glob('lock_*.json'):
 file.replace(Path('original_locks')/file.name)
def change(path,old,new):
 p=Path(path)
 t=p.read_text()
 assert t.count(old)==1,(p,old,t.count(old))
 p.write_text(t.replace(old,new))
# All three writers use a single Transformer call. Eliminate the state and clock input.
f='lab/bank.py'
change(f,'self.input=nn.Linear(256*2+3,dim)','self.input=nn.Linear(256,dim)')
p=Path(f);t=p.read_text()
t=t[:t.index(' def velocity(')]+''' def solve(self,H,tag,phase,steps=None):
  code=self.code(torch.cat([tag.reshape(-1,64),F.one_hot(phase,len(PHASE)).float()],1))
  return self.out(self.layers(self.input(H)+code[:,None])).float()*.4
'''+t[t.index('def select('):]
p.write_text(t)
for f in ['final/wordflow.py','lab/compile2.py','final/basket_code.py']:
 p=Path(f);t=p.read_text()
 a=t.index('   t1=torch.rand(')
 b=t.index('   fm=',a)
 c=t.index('\n',b)
 t=t[:a]+'''   delta=w.solve(h,tag,k)
   fm=(delta-target).square().mean()/target.square().mean().clamp_min(1.e-7)'''+t[c:]
 t=t.replace('    delta=w.solve(h,tag,k,2)\n','')
 p.write_text(t)
for f in ['lab/bank.py','lab/compile2.py','final/wordflow.py','final/basket_code.py']:
 p=Path(f)
 t=p.read_text().replace('SkillFlow','DirectWriter')
 t=t.replace("'flow'","'regressor'").replace('Conditional flow','Direct regression')
 t=t.replace('flow=w.state_dict()','regressor=w.state_dict()').replace('flow=float(fm','regression=float(fm')
 if f=='lab/bank.py':
  # The legacy training entry point referenced a removed velocity method.
  start=t.index('def make_bank(')
  end=t.index('def candidates(')
  t=t[:t.rfind('@',0,start)]+t[end:]
  t=t[:t.index('@torch.inference_mode()\ndef test(')]
 p.write_text(t)
 compile(t,f,'exec')
change('final/world.py',"os.environ['MUJOCO_GL']='glfw'","os.environ['MUJOCO_GL']='egl'")
change('final/world.py',"if __name__=='__main__':","import draw_once,sys\ndraw_once.install(sys.modules[__name__])\nif __name__=='__main__':")
p=Path('sim/Scripts/python.exe')
launcher=p.with_suffix('.new')
launcher.write_text('#!/bin/bash\nexec "'+str(base/'env/bin/python')+'" "$@"\n')
launcher.chmod(0o755)
launcher.replace(p)
for name in ['native_jobs','plus_jobs','basket_plan']:
 file=Path('final/plan')/(name+'.json')
 assert file.read_bytes()==(src/file).read_bytes()
# No checkpoint in the new namespace before its new training has succeeded.
for f in ['lab/memory/refine_A.pt','final/model/writer.pt','final/model/basket_writer.pt']:
 p=Path(f)
 if p.exists():p.replace(Path('archive')/p.name)
print('New run initialized. Archived job lists unchanged. Separate checkpoints.',flush=True)
