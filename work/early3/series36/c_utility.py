"""Knowledge supplied only by independent text counts. Compile 8x8 tables without any world access."""
from relate import *
def project(counts,perm):
 ans=np.empty_like(counts)
 ans[np.ix_(perm,perm)]=counts
 return ans
def compile_rules():
 r=np.random.default_rng(956428)
 for s in seeds:
  keys,d=read_side(s);out={}
  h=np.load(f'raw/unaligned_{s}.npz')
  ni=np.where(h['modes']=='likelihood')[0][0]
  for N in [32,128,512,2048]:
   j=sizes.index(N)
   rule=defaultdict(list)
   for w in range(16):
    A=counts(d['Chinese'][w]);Z=counts(d['other'][w]);B=counts(d['motion'][w,:N+1])
    pa=h['picks'][0,w,j,ni];pz=h['picks'][1,w,j,ni]
    a,b=project(A,pa),project(Z,pz)
    rule['local'].append(prob(B));rule['pool'].append(prob(B+a));rule['unrelated'].append(prob(B+b))
    rule['text'].append(prob(a));rule['flat'].append(np.ones_like(a)/8)
    if N in [128,512]:
     # Null check is run on the same short prefixes on both sides.
     cfg=np.load(f'raw/reject_{s}.npz')
     status=cfg['report']
     for k,name,m in [(0,'checked',a),(1,'checkedOther',b)]:
      keep=(status[:,0]==k)&(status[:,1]==w)&(status[:,2]==N)
      # Only accept when the check and the proposed full-text permutation also agree.
      yes=status[keep][0,3]>.95 and (cfg['chosen'][keep][0]==(pa if k==0 else pz)).all()
      rule[name].append(prob(B+(m if yes else 0)))
    if N==512:
     # Fixed calibration, explicit signal that the law changed. No observation from the new target world.
     rule['old'].append(prob(a))
     for size in [32,128,512,2048,8192]:
      new=counts(d['other'][w,:size+1])
      rule[f'lesson{size}'].append(prob(project(new,pa)))
     rule['shuffled'].append(prob(project(counts(r.permutation(d['other'][w])),pa)))
     rule['misname'].append(prob(project(Z,r.permutation(pa))))
   for k,v in rule.items():out[f'{N}_{k}']=np.stack(v)
  np.savez_compressed(f'models/lesson_{s}.npz',**out)
if __name__=='__main__':compile_rules()
