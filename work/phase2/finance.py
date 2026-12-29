import numpy as np, hashlib
from pathlib import Path
def prepare():
 src=Path('findata.npz')
 with np.load(src) as z:
  x=z['x'].astype('f');t=z['dates'].astype('i')
 assert x.shape==(8817,10) and np.all(np.diff(t)>0) and np.min(x)>-90
 def rows(lo,hi,stride):
  seq=np.where((t>=lo)&(t<hi))[0]
  ids=seq[np.arange(0,len(seq)-39,stride)[:,None]+np.arange(40)]
  return x[ids[:,:30]],x[ids[:,30:]],t[ids]
 a,af,ta=rows(19900101,20100101,1)
 b,bf,tb=rows(20100101,20150101,2)
 c,cf,tc=rows(20150101,20250101,10)
 def words(y):
  z=y.mean(-1)
  # historical quantities only, correlation change of the residual dependence structure
  def corr(u):
   h=(u-u.mean(1,keepdims=True))/np.maximum(.001,u.std(1,keepdims=True))
   return (h.transpose(0,2,1)@h)/h.shape[1]
  return dict(volatility=z[:,-10:].std(1),decorrelation=np.linalg.norm(corr(y[:,:20])-corr(y[:,20:]),axis=(1,2)),
    dispersion=y.std(2).mean(1),fall=-z.sum(1),jump=np.abs(z).max(1),
    clustering=np.abs(np.diff(z,axis=1)).mean(1),last_return=z[:,-1],dependence=corr(y).mean((1,2)))
 w=words(b); v=words(c)
 limit=np.quantile(af.mean(2).std(1),.8)
 return [dict(name='finance',train=a,cal=b,test=c,cal_words=w,
  program=['volatility','decorrelation'],rate=dict(volatility=.35,decorrelation=.35),
  truth={'program':cf.mean(2).std(1)>limit},
  controls=v,cal_controls=w,groups=tc[:,30]//10000,
  meta=dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),target='Next ten trading day volatility of ten-industry equal mean above 1990-2009 80th percentile; nonoverlapping targets, overlapping histories. These years have been seen in previous research. No trading.',
   cutoff=float(limit),years=['1990-2009','2010-14','2015-24'],test_starts=tc[:,30].tolist()))]
