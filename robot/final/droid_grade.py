from registry import *
import csv,numpy as np
from scipy.stats import rankdata
def auc(y,s):
 y=np.array(y).astype(bool);s=np.asarray(s)
 return float((rankdata(s)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())) if y.any()and not y.all() else None
def metrics(y,s,ep):
 p=s>0;q=y.astype(bool);u=np.unique(ep)
 stats={}
 if q.any()and (~q).any():
  stats=dict(auc=auc(y,s),ba=float(.5*(p[q].mean()+(~p[~q]).mean())))
 return dict(n=len(y),positive=int(q.sum()),tp=int(sum(p&q)),fp=int(sum(p&~q)),acc=float((p==q).mean()),n_episode=len(u),mean_episode_acc=float(np.mean([(p[ep==j]==q[ep==j]).mean()for j in u])),**stats)
def run():
 for k,v in read(P/'lock_real.json').items():assert sha(Path('final')/k)==v
 with (P/'real_review.tsv').open(encoding='utf-8-sig')as f:r=list(csv.DictReader(f,delimiter='\t'))
 assert sha(P/'real_review.tsv')=='b4eceb0e2845a7de6fbdc955b8c0509a5cc7bac121ae2d6779d1282c0385a4ad'
 ep=np.repeat(np.array([int(x['id'].split('_')[0])for x in r]),2)
 y=np.array([x[q]for x in r for q in ['pre','held']])
 known=(y!='?');even=np.arange(len(y))%2==0;idle=np.repeat(np.array(['idle'in x['id']for x in r]),2)
 sets={'mid':known&~even,'on':known&~even&~idle,'all':known,'pre':known&even}
 v=np.where(known,y,'0').astype(int)
 from real_index import data
 E,I,S,A=data();rows=read(P/'episodes_test.json')
 ref=np.array([np.flatnonzero(E==a['ep'])[0]+a[q] for a in rows for q in ['pre','t']])
 allpred=dict(command=.5-A[ref,-1],state=S[ref,-1]-.5)
 for k in ['ep','wrist']:
  d=read(R/f'real_output_{k}.json')
  assert d['keys']==[x['id']+':'+q for x in r for q in ['pre','t']]
  for n,u in d['scores'].items():allpred[k+'_'+n]=np.array(u)
 result={tag:{k:metrics(v[ix],p[ix],ep[ix])for k,p in allpred.items()}for tag,ix in sets.items()}
 for k,o in result['mid'].items():
  if ('swap'in k or 'remote'in k or 'channel'in k):continue
  print(k,o['n'],o['tp'],o['fp'],round(o['ba'],3),round(o['auc'],3),round(result['on'][k]['ba'],3))
 result['indeterminate']=int((~known&~even).sum())
 save(R/'real_grade.json',result)
if __name__=='__main__':run()
