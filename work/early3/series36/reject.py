"""Held-out permission to abstain under non-common laws. One posterior probability with equal prior on shared and separate laws."""
from relate import *
from scipy.special import gammaln,logsumexp
from math import factorial
def relative(a,b):
 # Integrated evidence ratio with independent rowwise Jeffreys Dirichlet priors.
 # Per cell log B(a+b)-log B(a)-log B(b). Constants retained.
 n=len(a)
 s=gammaln(.5);q=gammaln(n*.5)
 bb=b.ravel().astype(np.int32)
 aa=a.ravel().astype(np.int32)
 lookup=gammaln(np.arange(int(aa.max()+bb.max())+1)+.5)
 term=np.zeros(len(per),float)
 for i in range(64):
  h=lookup[aa[i]+bb]-lookup[bb]-lookup[aa[i]]+s
  term+=h[edges[:,i]]
 ra=a.sum(1);rb=b.sum(1)
 extra=gammaln(ra[:,None]+rb[None]+.5*n)-gammaln(ra[:,None]+.5*n)-gammaln(rb[None]+.5*n)+q
 term-=extra[np.arange(n)[None,:],per].sum(1)
 return term
def run():
 for s in seeds:
  dest=f'raw/reject_{s}.npz'
  if Path(dest).exists():continue
  names,d=read_side(s);items=[]
  # Main outcomes are fixed-calibration probability of the single best translation, and explicit no-shared-law probability.
  z=[];chosen=[];cover=[]
  for g,(group,(a,b)) in enumerate(cases().items()):
   for j in range(len(d['motion'])):
    for l in [128,512,8192]:
     ca=counts(d[a][j,:l+1]);cb=counts(d[b][j,:l+1])
     if group=='reverse':cb=cb.T
     score=relative(ca,cb)
     summed=logsumexp(score)
     null=np.log(len(per));normalizer=np.logaddexp(summed,null)
     best=int(score.argmax())
     gap=float(np.exp(score[best]-normalizer))
     z.append((g,j,l,gap,np.exp(null-normalizer),np.exp(score[best]-summed),summed-null))
     chosen.append(per[best])
  np.savez_compressed(dest,report=z,chosen=chosen)
  print(s,len(z),flush=True)
if __name__=='__main__':run()
