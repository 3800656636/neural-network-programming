"""Merge only already sealed forecasts and blind ratings. No learned calibrator."""
from paired import *
from score_w import diff
from u_data import metadata_u
import csv
def measurements(cases):
 _,(E,I,_,S,G,A)=metadata_u()
 t=np.array([q['offset']+q['event']['t']for q in cases])
 pre=np.array([q['offset']+q['event']['pre']for q in cases])
 assert np.all(E[t]==[q['ep']for q in cases])and np.all(E[t+4]==E[t])and np.all(E[t]==E[pre])
 future=S[t+4]-S[pre]
 future[:,3:]=np.arctan2(np.sin(future[:,3:]),np.cos(future[:,3:]))
 y=np.c_[future[:,:3]/.13,future[:,3:]/.55,(G[t+4]-.5)/.44]
 return dict(height=S[t,2]-S[pre,2]-.015,gap=A[t]-G[t]-.04,always=t*0+1.,grip=.945-G[t]),y
def analyze():
 for part in ['u_method','u_prediction','u_images','u_blind']:
  for k,v in read(P/f'lock_{part}.json').items():assert sha(Path(k))==v,k
 obs=read(P/'u_split.json')['blind']
 grade=list(csv.DictReader((P/'u_blind.tsv').open(encoding='utf-8-sig'),delimiter='\t'))
 assert len(grade)==len(obs)==len(set(q['ep']for q in obs))==200
 assert [int(r['num'])for r in grade]==list(range(200))and all(r['held']in ['?','1','0']for r in grade)
 select=np.array([r['held']!='?'for r in grade]);y=np.array([r['held']=='1'for r in grade])[select]
 extra,truth=measurements(obs)
 r=read(R/'u_holdout.json')
 x={q:np.array(r[q])for q in ['base_rise','base_unsup','short_rise','short_unsup','pre_rise','pre_unsup','c','c_pre','c_swap','c_same','c_rotate','c_remote']}
 x.update(extra)
 z=lambda name:np.array(r[name+'_pose'])[:,2]*.13
 x['original_forecast']=z('base')-.015
 x['short_forecast']=z('short')-.015
 n=len(y)
 out=dict(count=200,visible=n,positive=int(y.sum()),negative=int((~y).sum()),abstained=200-n,cls={},intervention={},subgroups={},contrasts={})
 for name,v in x.items():
  table=cls(y,v[select],interval=True)
  table.update(bounds=[table['correct']/200,(200-n+table['correct'])/200],unseen_yes=int(sum(v[~select]>0)))
  out['cls'][name]=table
  if name not in ('c_pre','c_swap','c_same','c_rotate','c_remote'):
   print(name,table['correct'],round(table['auc'],3),round(table['ba'],3))
 for name in ['base_rise','base_unsup','c','height','original_forecast','gap']:
  out['subgroups'][name]={}
  for group,idx in {'lifting':x['height'][select]>0,'other':x['height'][select]<=0}.items():
   if idx.any():out['subgroups'][name][group]=cls(y[idx],x[name][select][idx],interval=True)
 for name in ['c','short_rise','pre_rise','base_unsup','original_forecast','height','gap','always']:
  out['contrasts'][name]=diff(y,x['base_rise'][select],x[name][select])
 def err(name):
  return np.array(r[name+'_mse']),abs(z(name)-truth[:,2]*.13),abs(np.array(r[name+'_pose'])-truth).mean(1)
 base=err('base');kinds=('vision','height','all_axes')
 out['observed_forecast']={k:float(v.mean())for k,v in zip(kinds,base)}
 for arm in ['rise','unsup']:
  first=x['base_'+arm];a=first>0
  out['intervention'][arm]={}
  for test in ['swap','same','remote','mean']:
   name=arm+'_'+test
   v=np.array(r[name+'_'+arm]);u=v>0
   delta=(u!=a)
   d=dict(visible_flips=int(delta[select].sum()),all_flips=int(delta.sum()),magnitude=float(abs(v-first).mean()),
           after=cls(y,v[select]),contrast=paired(a[select]==y,u[select]==y),cost={})
   for key,old,new in zip(kinds,base,err(name)):
    cost=new-old;d['cost'][key]=dict(delta=float(cost.mean()),ci=ci(cost))
   d.update(height_delta_mean_abs=float(abs(z(name)-z('base')).mean()))
   out['intervention'][arm][test]=d
   x[name]=v
 for i,(a,b)in enumerate(zip(obs,grade)):
  assert i==a['num'];e=a['event']
  b.update(episode=a['ep'],time=e['t'],pre=e['pre'],start=e['start'],end=e['end'])
  b.update({k:float(v[i])for k,v in x.items()})
 with (R/'u_scores.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(grade[0]));w.writeheader();w.writerows(grade)
 save(R/'u_summary.json',out)
 print('primary',out['cls']['base_rise'],out['contrasts']['c'])
if __name__=='__main__':analyze()
