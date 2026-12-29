"""Local reproduction inventory, no user-specific environment variables or access tokens."""
from pathlib import Path
from importlib import metadata
import sys,platform,hashlib,json
def version(k):
 try:return metadata.version(k)
 except metadata.PackageNotFoundError:return None
def hashfile(t):
 s=hashlib.sha256()
 with t.open('rb')as file:
  for r in iter(lambda:file.read(4*1024*1024),b''):s.update(r)
 return s.hexdigest()
def record(branch):
 packages='numpy scipy scipy-stubs scikit-learn torch torchvision h5py pillow requests av pyarrow mujoco robosuite bddl gym gymnasium glfw pyyaml lxml numba einops timm iopath fvcore opencv-python'.split()
 if branch=='policy':sys.path.insert(0,'lab/isolated')
 v={k:version(k)for k in packages};d=dict(python=sys.version,system=platform.platform(),packages={k:t for k,t in v.items()if t})
 if branch=='policy':
  d['external']={}
  for root in ('LIBERO-master/libero/libero','final/lp/libero/libero','vjepa2/src'):
   x=Path(root);nodes=sorted(x.rglob('*.py'))
   dat={p.relative_to(x).as_posix():hashfile(p)for p in nodes}
   d['external'][root]=dict(count=len(dat),sha=hashlib.sha256(json.dumps(dat,sort_keys=True).encode()).hexdigest(),files=dat)
 Path('final/record/inventory_'+branch+'.json').write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf8')
 print(branch,v)
if __name__=='__main__':record(sys.argv[1])
