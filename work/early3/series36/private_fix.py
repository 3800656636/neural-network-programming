from stats36 import *
# Preserve all data and script from the first pass. Content-equivalent reexecution in a later pass must produce bitwise-identical public fields.
import shutil
dumpdir=Path('raw/private_first');dumpdir.mkdir(exist_ok=True)
rows=[]
for name in ['private_prep.py','private_only.py','private_score.py','private_eval.py']:
 if not (dumpdir/name).exists():shutil.copy2(name,dumpdir/name)
for s in range(6101,6109):
 for panel,pattern in [('raw','private_reply_*.npz'),('raw','private_reply_*.json'),('models','private_state_*.npz')]:
  path=Path(panel)/pattern.replace('*',str(s))
  if not (dumpdir/path.name).exists():shutil.copy2(path,dumpdir/path.name)
 idx=np.load(f'data/private_vault_{s}.npz')['restore']
 old=np.load(dumpdir/f'private_reply_{s}.npz')
 p=np.load(dumpdir/f'private_state_{s}.npz')['p']
 for typ,y in [('native',old['native']),('proposalsA',p[:,0])]:
  r=y[idx].reshape(-1,8,np.prod(y.shape[1:]))
  diff=np.ptp(r,axis=1).max(1)
  rows.append(dict(seed=s,field=typ,unequal=(diff>0).sum(),groups=len(r),max=diff.max()))
write('summary/private_numeric.csv',rows)
a=(dumpdir/'private_prep.py').read_text(encoding='utf-8-sig')
a=a.replace("imgs=a.flatten(0,1)","imgs=a.flatten(0,1)\n imgs,back=torch.unique(imgs,dim=0,return_inverse=True)").replace("p=p.reshape(len(a),2,3,24)","p=p[back].reshape(len(a),2,3,24)")
Path('private_prep.py').write_text(a,encoding='utf-8')
b=(dumpdir/'private_only.py').read_text(encoding='utf-8-sig')
b=b.replace(" def original():"," def identical(x):\n  # Exact memoization only. Equal inputs always reuse the same deterministic result irrespective of SIMD lanes.\n  unique,back=torch.unique(x,dim=0,return_inverse=True)\n  return dev(unique)[back]\n def original():").replace("return dev(state[:,0]),dev(state[:,1])","return identical(state[:,0]),identical(state[:,1])").replace("vv=dev(tmp[:,1])","vv=identical(tmp[:,1])")
Path('private_only.py').write_text(b,encoding='utf-8')

