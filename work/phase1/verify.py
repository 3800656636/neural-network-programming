import hashlib,json
from pathlib import Path
def check(path,expected):
 with Path(path).open('rb')as f:
  actual=hashlib.file_digest(f,'sha256').hexdigest()
 print(path,actual,flush=True)
 if actual!=expected:raise RuntimeError(path)
if __name__=='__main__':
 from download import tasks,hf
 check('weights/vjepa2_1_vitb_dist_vitG_384.pt','848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d')
 for task in ['bowl','close','combo']:
  sha=next(r['lfs']['sha256']for r in hf['siblings']if r['rfilename']==tasks[task]+'.hdf5')
  check('data/'+task+'.hdf5',sha)
 print('OK',hf['sha'])
