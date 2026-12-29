# C2: anchors from geometry and unpaired transition probabilities. The first function never consumes a bilingual key.
from relate import *
from scipy.spatial.distance import pdist,squareform
from cnvectors import norm
from scipy.special import softmax
def centered(x):
 g=squareform(pdist(x));idx=~np.eye(len(g),dtype=bool)
 g[idx]=(g[idx]-g[idx].mean())/g[idx].std()
 return g
def nomination(s,words):
 db=np.load('data/cnvectors.npz');w=dict(zip(db['keys'],norm(db['x'])))
 B=np.load(f'raw/motif_{s}.npz')
 layer=np.array([np.hstack((w['向'+t[-1]],w[t[0]+'速']))for t in words])
 mix=np.array([w['向'+t[-1]]+w[t[0]+'速']for t in words])
 # No claim of blindness for the following relative geometry. It expresses antonymy and twofold speed but never fixes sensor orientation.
 rel=dict(右=[1,0],左=[-1,0],上=[0,1],下=[0,-1])
 diag=np.array([np.array(rel[t[-1]])*(1+int(t.startswith('快')))for t in words])
 geo={}
 for u,e in [('word',layer),('sum',mix),('prior',diag)]:
  for z,p in [('prop',B['param'].reshape(8,-1)),('write',B['effect'])]:
   sc=centered(p).ravel()[edges]@centered(e).ravel()
   geo[u+'_'+z]=sc
 return geo
def run():
 from judge_relate import labels
 rng=np.random.default_rng(61051)
 rows=[];geo_rows=[];picks={}
 for s in seeds:
  names,d=read_side(s)
  geo=nomination(s,names)
  # Evaluation information and explicitly supervised branches only, below this boundary.
  assert (names==labels(s)[0]).all()
  y=labels(s)[1]
  for key,f in geo.items():
   tied=np.flatnonzero(np.abs(f-f.max())<1e-6);pred=per[tied]
   geo_rows.append(dict(seed=s,mode=key,nopt=len(tied),word=(pred==y).mean(),all=(pred==y).all(1).mean(),possible=(pred==y).all(1).any()))
  for j,(L,B) in enumerate(zip(d['Chinese'],d['motion'])):
   seq=rng.permutation(8)
   f_prior=geo['prior_write']
   geo_guess=per[rng.choice(np.flatnonzero(np.abs(f_prior-f_prior.max())<1e-6))]
   false=rng.permutation(y)
   # At first stage a 32-transition independent sample on each side nominates up to two links.
   d0=counts(B[:33]).ravel()[edges]@np.log(prob(counts(L[:33]))).ravel()
   p=softmax(d0)
   M=np.stack([np.bincount(per[:,i],weights=p,minlength=8)for i in range(8)])
   raw=per[d0.argmax()]
   chosen=M[np.arange(8),raw].argsort()[-2:]
   # Out-of-sample update receives fresh anonymous clips; existing evidence is replaced.
   for l in [32,128,512]:
    q=counts(B[:l+1]).ravel()[edges]@np.log(prob(counts(L[:l+1]))).ravel() if l!=32 else d0
    def logit(links,address,hard):
     nerr=(per[:,address]!=links[address]).sum(1)
     return q-((nerr>0)*1e10 if hard else nerr*np.log(.9*7/.1))
    def log(tag,ix,anchors,hard):
     score=logit(anchors,ix,hard) if len(ix) else q
     solution=per[score.argmax()]
     ok=solution==y;other=np.ones(8,bool);other[ix]=False
     wrong=anchors[ix]!=y[ix]
     posterior=softmax(score)
     cov=np.array([np.bincount(per[:,a],weights=posterior,minlength=8).max()for a in range(8)])>.95
     rows.append(dict(seed=s,world=j,budget=l,mode=tag,anchors=len(ix),initialWrong=wrong.sum(),word=ok.mean(),unseen=ok[other].mean() if other.any() else 1.,exact=ok.all(),corrected=ok[ix][wrong].sum(),confirmed=cov.sum(),falseConfirmed=(cov&~ok).sum()))
    log('none',seq[:0],raw,False)
    for m in [1,2,4,6]:
     log('given',seq[:m],y,True)
    for tag,anchors,ix in [('random',false,seq[:2]),('graph',raw,chosen),('effects_prior',geo_guess,seq[:2]),('bad',np.roll(y,1),seq[:2])]:
     for hard in [True,False]:log(tag+('_lock'if hard else '_soft'),ix,anchors,hard)
    # Validate nominations by a separate, deliberately weak prior from an independent episode segment.
    f1=counts(B[512:641]).ravel()[edges]@np.log(prob(counts(L[512:641]))).ravel()
    cross=per[f1.argmax()];ok=chosen[cross[chosen]==raw[chosen]]
    log('validated',ok,raw,False)
  print(s,len(rows),flush=True)
 dump('summary/C2_prior.csv',geo_rows);dump('summary/C2_world.csv',rows)
 dump('summary/C2.csv',agg(rows,['budget','mode','anchors'],['initialWrong','word','unseen','exact','corrected','confirmed','falseConfirmed']))
if __name__=='__main__':run()
