"""Post-lock auditing. One statistical unit is an episode, not an axis, camera, or frame."""
from offline_stats import *
import pyarrow.parquet as pq,itertools
def load(key):
 if key=='main':
  f=np.load(R/'vision_only.npz')
  d=dict(zip(f['cols'],f['rows'].T))
  u=np.load(R/'prior_predictions.npz');np.testing.assert_array_equal(f['rows'][:,:2],u['ix'])
  d['armed']=u['run']
  for k in ['prior','both']:d[k]=u['values'][:,list(u['cols']).index(k)]
  h=np.load(M/'Cstate.npz');sn=[np.load(M/f'fieldmean_{k}.npz')for k in [80,90]]
  x=np.vstack([s['d']for s in sn]);d['status']=(x-h['mu'])@h['q']-h['offset']
  extra=read(R/'C_audit.json')
  return d,dict(zip(extra['columns'],np.array(extra['data']).T))
 f=np.load(R/f'vision_{key}.npz')
 return dict(zip(f['cols'],f['rows'].T)),None
def calc(key,table,base,state,original):
 d,e=load(key)
 for k in ['episode','window','t']:np.testing.assert_array_equal(d[k],original[k])
 ep=d['episode'].astype(int);idx=base[ep]+d['t'].astype(int)
 np.testing.assert_array_equal(table['episode_index'].to_numpy()[idx+4],ep)
 V=state[idx+4,:3]-state[idx,:3];event=abs(V)>.01
 measured=state[idx+4,6]>.5;score=d['status']
 tests={k:np.stack([d[k+str(i)]for i in range(3)],1)for k in ('coef','wrong','pulse','previous')}
 C=tests['coef']
 success={k:(x>0)==(V>0)for k,x in tests.items()}
 stats={};by_axis=[]
 for j in range(3):
  sel=event[:,j];out=V[sel,j]>0;guess=C[sel,j]
  by_axis.append(dict(count=int(sel.sum()),accuracy=((guess>0)==out).mean(),auc=auc(guess,out),positive=out.mean()))
 examples={};rows=[]
 for i in range(80,100):
  valid=ep==i;t=(d['window']>0)&valid;signs=event&valid[:,None]
  a=event[:,2]&t
  # A diagnostic of the requested vertical component, not a state probe trained on pose.
  y=V[a,2]>0
  cont=2*tests['previous'][a,2];arg=d['armed'][a]*.5
  row=dict(view=key,episode=i,n=valid.sum(),events=signs.sum(),auc=auc(score[valid],measured[valid]),
        status_acc=((score[valid]>0)==measured[valid]).mean(),
        **{k:float(s[signs].mean())for k,s in success.items()},
        **{k:float(e[k][i-80]if e is not None else d[k][valid].mean())for k in ['normal','erase','hold']},
        **{k:float(d[k][t].mean())for k in ['neutral','carry','prior','both','reverse','shifted']},
        n_up=len(y),n_armed=int(d['armed'][a].sum()),carry_sign=int(((cont>0)==y).sum()),both_sign=int(((cont+arg>0)==y).sum()),inv_sign=int(((cont-arg>0)==y).sum()))
  rows.append(row)
  examples[i]=dict(t=d['t'][valid].astype(int),actual=(state[idx[valid]+4,6]).round(4),score=score[valid].round(5),
     motion=V[valid,2].round(5),coef=C[valid,2].round(5),armed=d['armed'][valid].astype(int),accuracy=round(row['coef'],4),auc=round(row['auc'],4)if row['auc']!=None else None)
 clean={k:np.array([r[k]for r in rows if r[k]!=None])for k in rows[0]if k not in ['view','episode']}
 for k in ['auc','status_acc','coef','pulse','previous','wrong','hold','normal','erase','neutral','prior','carry','both']:
  stats[k]=conf(clean[k])
 for k,j in [('coef','wrong'),('hold','normal'),('erase','normal'),('neutral','carry'),('neutral','prior'),('carry','both')]:
  stats[k+'_'+j]=conf(clean[k]-clean[j])
 yp=clean['n_up'].sum()
 z=dict(n=len(ep),axis_events=event.sum(),pooled_accuracy=success['coef'][event].mean(),axes=by_axis,
   conditional_sign={k:clean[k].sum()/yp for k in ('carry_sign','both_sign','inv_sign')},vertical_tasks=yp,stats=stats,
   grip_auc=auc(score,measured),balanced=.5*((score[measured]>0).mean()+(score[~measured]<=0).mean()))
 return z,rows,examples
def score():
 tab=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index','frame_index'])
 base=np.flatnonzero(tab['frame_index'].to_numpy()==0);state=np.stack(tab['observation.state'].to_numpy())
 combined={};allrows=[];detail={}
 main,_=load('main')
 for key in ['main','side','wrist']:
  meta,rows,chart=calc(key,tab,base,state,main)
  allrows+=rows;combined[key]=meta;detail[key]=chart
  print(key,{k:round(float(v['mean']),6)for k,v in meta['stats'].items()if k in ('auc','coef','wrong','normal','hold','erase','neutral_carry','neutral_prior','carry_both')},'sign',meta['conditional_sign'])
  if key!='main':
   meta['paired_vs_main']={k:conf([y[k]-x[k]for x,y in zip(allrows[:20],rows)if x[k]!=None])for k in ['auc','coef','normal']}
 assert abs(combined['main']['stats']['coef']['mean']-read(R/'vision_score.json')['stats']['acc_coef']['mean'])<1.e-7
 savecsv(R/'multiview.csv',allrows)
 dump(R/'multiview.json',combined)
 dump(R/'signals.json',detail)
if __name__=='__main__':score()
