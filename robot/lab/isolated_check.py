"""A clean-directory deployment check with only two checkpoints and past camera-feature streams."""
from pathlib import Path
import os,json,hashlib,sys
from distill import test
import numpy as np
def main():
 root=Path.cwd()
 target=(root/'lab'/'independent_test').resolve()
 assert target.parent==root/'lab'
 keep=['memory/C.pt','memory/wrist_student.pt']+[f'real/wrist{i}.npz'for i in range(80,100)]
 # Hard links share immutable storage. No separate camera copy or teacher file is created.
 for rel in keep:
  src=root/'lab'/rel;dst=target/'lab'/rel
  dst.parent.mkdir(exist_ok=True,parents=True)
  if not dst.exists():os.link(src,dst)
  assert os.path.samefile(src,dst)
 out=target/'lab/record';out.mkdir(exist_ok=True,parents=True)
 seen=set()
 allowed={os.path.normcase(str(target/'lab'/p))for p in keep}
 def audit(kind,args):
  if kind!='open'or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
  if path.endswith(('.pt','.npy','.npz','.parquet','.mp4','.hdf5','.safetensors','.bin')):
   if path==os.path.normcase(str(out/'student_pred.npy')):return
   if path not in allowed:raise PermissionError('isolated run cannot access '+path)
   seen.add(path)
 os.chdir(target)
 sys.addaudithook(audit)
 test()
 assert seen==allowed,(len(seen),len(allowed))
 Path('passed.json').write_text(json.dumps(dict(only=keep,opened=len(seen),sha=hashlib.sha256(Path('lab/record/student_pred.npy').read_bytes()).hexdigest()),indent=1))
if __name__=='__main__':main()
