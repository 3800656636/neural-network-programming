"""Shared statistical utilities. Resample whole units; exact paired test conditions on discordance.
Nominal conditional intervals do not generalize beyond the tested tasks or common starts.
"""
import numpy as np,collections,math
from scipy.stats import binomtest,rankdata
from registry import *
def lines(file):
 if not file.exists():return []
 with file.open(encoding='utf8')as f:return [json.loads(l)for l in f if l.strip()]
def ci(v,groups=None,rep=8000,seed=15771):
 x=np.asarray(v,float)
 if not len(x):return None
 ind=np.arange(len(v))if groups is None else np.asarray(groups)
 u,c=np.unique(ind,return_inverse=True)
 a=np.bincount(c,weights=x);n=np.bincount(c)
 if len(u)<2:return None
 rng=np.random.default_rng(seed)
 d=[]
 for j in range(0,rep,400):
  ids=rng.integers(len(n),size=(min(rep-j,400),len(n)))
  d.append(a[ids].sum(1)/n[ids].sum(1))
 return [float(w)for w in np.quantile(np.concatenate(d),[.025,.975])]
def wilson(k,n,z=1.95996398454):
 if not n:return None
 t=z*z/n;x=k/n
 return [(x+t*.5+sgn*z*math.sqrt((x*(1-x)+t*.25)/n))/(1+t)for sgn in (-1.,1.)]
def paired(a,b,groups=None):
 a=np.array(a,dtype=bool);b=np.array(b,dtype=bool);assert a.shape==b.shape
 d=a.astype(float)-b;pos=int((d>0).sum());neg=int((d<0).sum())
 ret=dict(n=len(a),main=int(a.sum()),base=int(b.sum()),won=pos,lost=neg,gain=float(d.mean()),interval=ci(d),
          paired_p=float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.)
 if groups is not None:
  ids,g=np.unique(groups,return_inverse=True);ret.update(clusters=len(ids),cluster_ci=ci(d,groups))
  w=np.bincount(g,weights=d);non=w[w!=0];k=len(non);val=abs(non.sum())
  if k==0:p=1.
  elif k<=16:
   signed=2*((np.arange(2**k)[:,None]>>np.arange(k))&1)-1
   p=float(np.mean(np.abs(signed@non)>=val))
  else:
   rng=np.random.default_rng(9213);hit=0
   for _ in range(40):
    z=rng.integers(2,size=(1000,k),dtype=np.int8)*2-1
    hit+=int((np.abs(z@non)>=val).sum())
   p=float((hit+1)/40001)
  ret.update(cluster_p=p)
 return ret
def auc(y,s):
 y=np.asarray(y,bool)
 if not y.any()or y.all():return None
 return float((rankdata(s)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))
def cls(y,s,groups=None,interval=False):
 y=np.asarray(y,bool);s=np.asarray(s,float);p=s>0;t=p==y
 q=dict(n=len(y),pos=int(y.sum()),tp=int((p&y).sum()),fn=int((~p&y).sum()),tn=int((~p&~y).sum()),fp=int((p&~y).sum()),
     correct=int(t.sum()),accuracy=float(t.mean()),auc=auc(y,s),ba=float(.5*(p[y].mean()+(~p[~y]).mean()))if y.any()and not y.all()else None)
 if interval:q.update(interval=ci(t,groups))
 if interval and q['auc']is not None:
  # per-cluster counts and pair contribution U-statistic, with ties.
  idx=np.arange(len(y))if groups is None else np.asarray(groups);keys,z=np.unique(idx,return_inverse=True)
  yp,yn=np.bincount(z,weights=1.*y),np.bincount(z,weights=1.*~y)
  win=np.zeros((len(keys),len(keys)));u=s[y,None]-s[~y]
  np.add.at(win,(z[y,None],z[~y]),(u>0)+.5*(u==0))
  hitp=np.bincount(z,weights=(p&y));hitn=np.bincount(z,weights=(~p&~y))
  rng=np.random.default_rng(651);w=rng.multinomial(len(keys),[1/len(keys)]*len(keys),size=5000).astype(float)
  w=w[((w@yp)>0)&((w@yn)>0)]
  if len(w):
   ba=.5*((w@hitp)/(w@yp)+(w@hitn)/(w@yn));vv=(w@win*w).sum(1)/((w@yp)*(w@yn))
   q['auc_interval']=np.quantile(vv,[.025,.975]).tolist();q['ba_interval']=np.quantile(ba,[.025,.975]).tolist()
 return q
def h_adjust(rows):
 # Holm across all declared comparisons in this family.
 ks=sorted(rows,key=lambda r:rows[r]['paired_p']);t=0.
 for i,k in enumerate(ks):
  q=rows[k];t=max(t,min(1.,q['paired_p']*(len(ks)-i)));q['holm']=t
 return rows

