"""Compute all outcomes after blind annotations are frozen. Unit is one novel DROID trajectory."""
from paired import *
import csv
def diff(y,first,second):
 y=np.asarray(y,bool)
 def parts(x):
  x=np.asarray(x);a=x[y,None]-x[~y]
  return ((a>0)+.5*(a==0)),(x[y]>0)*1.,(x[~y]<=0)*1.
 w,h,l=[a-b for a,b in zip(parts(first),parts(second))]
 rng=np.random.default_rng(349820);n=len(y);k=len(h)
 z=rng.multinomial(n,[1/n]*n,size=10000).astype(float)
 z=z[(z[:,:k].sum(1)>0)&(z[:,k:].sum(1)>0)]
 pos=z[:,:k];neg=z[:,k:];pos/=pos.sum(1)[:,None];neg/=neg.sum(1)[:,None]
 gain=(pos@w*neg).sum(1);bal=(pos@h+neg@l)*.5
 return dict(auc_gain=float(w.mean()),interval=np.quantile(gain,[.025,.975]).tolist(),
             ba_gain=float((h.mean()+l.mean())*.5),ba_interval=np.quantile(bal,[.025,.975]).tolist(),
             paired=paired((np.asarray(first)>0)==y,(np.asarray(second)>0)==y))
def sensor(items):
 from wrist_data import metadata
 _,(_,_,S,G,U,A)=metadata()
 j=[u['offset']+u['event']['t']for u in items]
 b=[u['offset']+u['event']['pre']for u in items]
 z=S[j,2]-S[b,2];v=G[j];g=A[j]
 return dict(always=np.ones(len(v)),state=.945-v,desired=g-.5,impedance=g-v-.04,up=z-.015,mechanical=np.minimum((g-v-.07)/.07,(z-.015)/.015))
def run():
 for part in ['w_method','w_prediction','w_blind']:
  for p,v in read(P/f'lock_{part}.json').items():assert sha(Path(p))==v,p
 items=read(P/'wrist.json')['blind'];raw=read(R/'wrist_test_output.json')
 rat=list(csv.DictReader((P/'wrist_blind.tsv').open(encoding='utf-8-sig'),delimiter='\t'))
 assert len(items)==len(rat)==len(set(i['ep']for i in items))==200 and [int(v['num'])for v in rat]==list(range(200))
 assert all(v['held']in ['1','0','?'] for v in rat)
 truth=np.array([r['held']=='1'for r in rat]);ok=np.array([r['held']!='?'for r in rat])
 y=truth[ok];n=len(y)
 result=dict(n=len(items),known=n,mis=int(200-n),held=int(y.sum()),empty=int((~y).sum()),cls={},intervene={},contrasts={})
 q=raw['outputs'];q.update({('old_'+k):x for k,x in raw['legacy']['scores'].items()})
 pre=raw['pre'];pre.update({('old_'+k):x for k,x in raw['legacy_pre'].items()})
 q.update({('sensor_'+k):x for k,x in sensor(items).items()})
 for name,x in q.items():
  v=np.array(x)
  assert v.shape==(200,)and np.isfinite(v).all(),name
  tab=cls(y,v[ok],interval=True)
  tab.update(pos_unknown=int(sum(v[~ok]>0)),low_acc=tab['correct']/200,high_acc=(tab['correct']+200-n)/200,all_pos=int(sum(v>0)))
  if name in pre:
   u=np.array(pre[name]);tab.update(before_positive=int(sum(u>0)),changed=int(sum((u>0)!=(v>0))))
  result['cls'][name]=tab
  if name in raw['interventions']:
   tests=raw['interventions'][name];answers={}
   for tag,score in tests.items():
    if not isinstance(score,dict):continue
    s=np.array(score['score']);changed=(s>0)!=(v>0)
    ds=np.array(score['forecast'])-tests['base_error'];dl=np.array(score['local'])-tests['base_site']
    answers[tag]=dict(after=cls(y,s[ok]),flip=int(sum(changed[ok])),flip_total=int(sum(changed)),mean_abs=float(abs(v-s).mean()),
                     forecast=float(ds.mean()),forecast_ci=ci(ds),site=float(dl.mean()),site_ci=ci(dl),
                     paired=paired((v[ok]>0)==y,(s[ok]>0)==y))
   result['intervene'][name]=answers
  print(name,n,tab['correct'],round(tab['auc'],3),round(tab['ba'],3),tab['all_pos'])
 for first,second in [('auto_gate','old_local_gate'),('auto_gate','sensor_impedance'),('motor_gate','auto_gate'),('motor_linear_V','motor_linear_Z'),('auto_neuron','auto_gate')]:
  result['contrasts'][first+'-'+second]=diff(y,np.array(q[first])[ok],np.array(q[second])[ok])
 for j,(u,v)in enumerate(zip(items,rat)):
  assert j==u['num'];r=u['event'];v.update(episode=u['ep'],frame=r['t'],pre=r['pre'],start=r['start'],end=r['end'])
  v.update({k:x[j]for k,x in q.items()})
  for name,test in raw['interventions'].items():
   for tag,score in test.items():
    if isinstance(score,dict):v[name+'_'+tag]=score['score'][j]
 with (R/'wrist_scores.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rat[0]));w.writeheader();w.writerows(rat)
 save(R/'wrist_summary.json',result)
 print('primary',result['contrasts']['auto_gate-old_local_gate'])
if __name__=='__main__':run()
