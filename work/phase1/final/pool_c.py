"""Descriptive synthesis after both blind locks. No re-fitting, re-orientation or exclusions."""
from paired import *
from score_w import diff,sensor
import csv
def crows():
 rows=[]
 for tag,fn in [('d2','blind_review'),('w','wrist_blind')]:
  for kind in ['blind','prediction']:
   for k,v in read(P/f'lock_{tag}_{kind}.json').items():assert sha(Path(k))==v,k
  ratings=list(csv.DictReader((P/f'{fn}.tsv').open(encoding='utf-8-sig'),delimiter='\t'))
  if tag=='d2':
   info=[dict(**x,event=x) for x in read(P/'independent.json')]
   pred=read(R/'prospective_hand.json');pre=pred['pre']
  else:
   info=read(P/'wrist.json')['blind']
   base=read(R/'wrist_test_output.json');pred=base['legacy'];pre=base['legacy_pre']
  assert len(info)==len(ratings)==200
  sen=sensor(info);q=pred['tests']['local_gate']
  for k,(i,r)in enumerate(zip(info,ratings)):
   assert int(r['num'])==i['num']==k
   s=pred['scores']['local_gate'][k];b=pre['local_gate'][k]
   row=dict(split=tag,num=k,ep=i['ep'],t=i['event']['t'],held=r['held'],now=s,before=b,delta=s-b,forecast=q['before_error'][k])
   for u in ['swap','remote','same','rotate']:row[u]=q[u][k];row[u+'_cost']=q[u+'_error'][k]-q['before_error'][k]
   for u,x in sen.items():row[u]=float(x[k])
   rows.append(row)
 assert len({r['ep']for r in rows})==400
 return rows
def evaluate(rows):
 calc=lambda k:np.array([r[k]for r in rows])
 sel=calc('held')!='?';y=calc('held')[sel]=='1'
 now=calc('now')
 names=['now','before','delta','up','state','impedance','mechanical','always','swap','remote','same','rotate']
 summary={k:cls(y,calc(k)[sel],interval=True)for k in names}
 d=dict(n=len(rows),unknown=int(sum(~sel)),judged=len(y),score=summary,
        best_accuracy=(summary['now']['correct']+int(sum(~sel)))/len(rows),
        worst_accuracy=summary['now']['correct']/len(rows),contrast={},intervene={})
 for tag in ['before','delta','up','state','mechanical']:
  d['contrast'][tag]=diff(y,now[sel],calc(tag)[sel])
 for tag in ['swap','remote','same','rotate']:
  costs=calc(tag+'_cost');change=(now>0)!=(calc(tag)>0)
  d['intervene'][tag]=dict(flip=int(change[sel].sum()),flip_total=int(change.sum()),abs_change=float(abs(now-calc(tag)).mean()),
               forecast_increase=float(costs.mean()),forecast_ci=ci(costs),
               accuracy=paired((now[sel]>0)==y,(calc(tag)[sel]>0)==y))
 up=calc('up')[sel]>0
 d['lifted']=cls(y[up],now[sel][up],interval=True)
 d['stationary']=cls(y[~up],now[sel][~up],interval=True)
 return d
def run():
 rows=crows();r=dict(rule=read(M/'cbind_wrist.json')['gate'])
 for part in ['d2','w','pool']:
  r[part]=evaluate([v for v in rows if part=='pool'or part==v['split']])
  q=r[part]
  print(part,{k:(round(t['auc'],3),round(t['ba'],3))for k,t in q['score'].items()})
  print(q['score']['now'],[q['intervene'][k]['flip']for k in q['intervene']])
 with (R/'c_check.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 save(R/'c_check.json',r)
if __name__=='__main__':run()
