"""Sealed-out physical evaluation. State is read only here."""
from offline_stats import *
import itertools,pyarrow.parquet as pq
def main():
 f=np.load(R/'vision_only.npz')
 d=dict(zip(f['cols'],f['rows'].T))
 tab=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index'])
 base=np.flatnonzero(tab['frame_index'].to_numpy()==0)
 state=np.stack(tab['observation.state'].to_numpy())[:,:3]
 ep=d['episode'].astype(int);idx=base[ep]+d['t'].astype(int)
 np.testing.assert_array_equal(tab['episode_index'].to_numpy()[idx+4],ep)
 delta=state[idx+4]-state[idx]
 threshold=.01;actual=abs(delta)>threshold
 print('windows',len(ep),'events',actual.sum(0))
 def score(x,y):
  return dict(n=len(y),prevalence=float(y.mean()),acc=float(((x>0)==y).mean()),auc=auc(x,y),ba=float(.5*((x[y]>0).mean()+(x[~y]<=0).mean())) if y.any()and not y.all()else None)
 result={};scores={}
 for k in ['coef','wrong','pulse','previous']:
  s=np.stack([d[k+str(j)]for j in range(3)],1)
  scores[k]=s
  result[k]=[score(s[a,j],delta[a,j]>0)for j,a in enumerate(actual.T)]
  result[k].append(score(s[actual],delta[actual]>0))
  print(k,[(round(t['acc'],3),round(t['auc'],3))for t in result[k]])
 pairs=[];together=[]
 for j,k in itertools.combinations(range(3),2):
  s,=np.where(actual[:,j]&actual[:,k])
  losses=np.stack([d[f'mix_{j}_{k}_{u}_{v}'][s]for u,v in itertools.product((-1,1),repeat=2)],1)
  guess=losses.argmin(1);y=2*(delta[s,j]>0)+(delta[s,k]>0)
  pair=dict(axes=[j,k],n=len(s),acc=(y==guess).mean(),counts=np.bincount(y,minlength=4),majority=np.bincount(y).max()/len(y),balanced=np.mean([(y[y==i]==guess[y==i]).mean() for i in np.unique(y)]))
  pairs.append(pair);together.extend(zip(ep[s],y,guess))
  print('pair',j,k,len(s),float(pair['acc']),float(pair['balanced']))
 t=np.array(together)
 cols=['neutral','carry','reverse','shifted','hold','direct']
 rows=[]
 for i in np.unique(ep):
  a=ep==i;m=actual&a[:,None]
  ix=t[:,0]==i
  rows.append(dict(episode=int(i),n=int(a.sum()),events=int(m.sum()),pairs=int(ix.sum()),pair_acc=float((t[ix,1]==t[ix,2]).mean())if ix.sum()else None,
     **{'acc_'+k:float(((s[m]>0)==(delta[m]>0)).mean())if m.sum()else None for k,s in scores.items()},
     **{'mse_'+c:d[c][a&(d['window']>0)].mean()for c in cols}))
 savecsv(R/'vision_episodes.csv',rows)
 stats={k:conf([e[k]for e in rows if e[k]!=None])for k in rows[0]if k.startswith(('acc_','pair_acc','mse_'))}
 for c in cols:stats['gain_'+c]=conf([e['mse_neutral']-e['mse_'+c]for e in rows])
 stats['acc_minus_wrong']=conf([e['acc_coef']-e['acc_wrong']for e in rows if e['events']])
 rates=dict(accuracy=float((t[:,1]==t[:,2]).mean()),count=len(t),balanced=np.mean([p['balanced']for p in pairs]))
 out=dict(translation_threshold=threshold,axes=result,pairs=pairs,allpairs=rates,stats=stats,gain=read(M/'vision_gain.json'))
 print('stats',[(k,round(float(v['mean']),6)) for k,v in stats.items()])
 dump(R/'vision_score.json',out)
if __name__=='__main__':main()
