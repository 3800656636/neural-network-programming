# Reporting boundary: no model, mapping, or codebook is trained here.
from relate import *
from scipy.optimize import linear_sum_assignment
def labels(s):
 a=np.load(f'data/vault_{s}.npz');z=np.load(f'raw/motif_{s}.npz')
 book=np.load(f'data/judge_stories_{s}.npz')['vocabulary']
 i=np.argsort(book);mat=np.bincount(a['test']*8+z['held'],minlength=64).reshape(8,8)
 x,y=linear_sum_assignment(-mat)
 return book[i],y[i],(mat[x,y].sum()/mat.sum())
def report():
 rows=[];curve=[];codes=[]
 for s in seeds:
  f=Path(f'raw/unaligned_{s}.npz')
  if not f.exists():continue
  names,expected,purity=labels(s)
  a=np.load(f)
  assert np.array_equal(a['names'],names)
  for k in range(8):codes.append(dict(seed=s,word=names[k],motif=expected[k],heldAccuracy=purity))
  match=a['picks']==expected
  for g,group in enumerate(a['groups']):
   for world in range(match.shape[1]):
    for j,l in enumerate(sizes):
     for m,method in enumerate(a['modes']):
      v=match[g,world,j,m]
      rows.append(dict(seed=s,world=world,group=group,transitions=l,method=method,word=v.mean(),all=v.all(),gap=a['gap'][g,world,j,m]))
  z=np.load(f'raw/anonymous_{s}.npz');truth=np.load(f'data/vault_{s}.npz')['test'];mh=np.load(f'raw/motif_{s}.npz')['held']
  for k in [4,8,12,16,24]:
   arr=z[f'ids_{k}_held']
   M=np.bincount((truth[:,None]*k+arr).ravel(),minlength=8*k).reshape(8,k)
   a,b=linear_sum_assignment(-M)
   chains,ids=np.unique(arr,axis=0,return_inverse=True)
   N=np.bincount(truth*len(chains)+ids.ravel(),minlength=8*len(chains)).reshape(8,len(chains))
   curve.append(dict(seed=s,k=k,termPurity=M.max(0).sum()/M.sum(),oneToOne=M[a,b].sum()/M.sum(),distinct=len(chains),chainPurity=N.max(0).sum()/N.sum(),autoPurity=purity))
 if not rows:return
 dump('summary/C1_words.csv',codes);dump('summary/C1_anonymous.csv',curve)
 dump('summary/C1_transition_world.csv',rows)
 dump('summary/C1_transition_seed.csv',agg(rows,['seed','group','transitions','method'],['word','all']))
 out=agg(rows,['group','transitions','method'],['word','all'])
 dump('summary/C1_transition.csv',out)
 for r in out:
  if (r['group']=='shared' and r['method']=='likelihood')or r['transitions']==8192:print(*r.values())
if __name__=='__main__':report()
