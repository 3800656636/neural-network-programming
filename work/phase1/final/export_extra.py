"""Add conditional and causal checks to the main CSV sheets. Only uses saved outputs."""
from report_data import csvout,rec,R,P,shutil,read,lines
import sys
def run(full=True):
 out={}
 for fn,label in [('c_check.csv','11_同一实机门复核.csv'),('u_scores.csv','12_公开实机U.csv')]:
  if full:assert (R/fn).exists()
  if (R/fn).exists():shutil.copyfile(R/fn,rec/label)
 tables=[]
 for key,lab in [('basket_rows','13_客厅程序'),('constant_pairs','14_场景固定写入'),('u_live_pairs','15_实机U移植'),('position_pairs','16_同初态命题定位漂移')]:
  src=R/(key+'.json')
  if full:assert src.exists(),src
  if not src.exists():continue
  data=read(src)
  if key=='basket_rows':rows=data
  elif key=='position_pairs':
   rows=[]
   for v in data:
    d=v.pop('features');rows.append(dict(**v,**d))
  else:
   rows=[];fixed=key=='constant_pairs'
   for v in data:
    for name,d in v['paths'].items():
     row=dict(key=v['key'],group=v['group'],case=v['case'],seed=v['seed'],init=v['init'],called=int(v['called']),arm=name,source=d['id'],success=int(d['success']),stable=int(d['stable']),ever=int(d['ever']),steps=d['steps'],in520=int(d['success']and d['steps']<=520))
     if fixed:
      s=v['signals']or {}
      row.update(displacement_m=d['shift'],norm=s.get('write'),prediction_norm=s.get('prediction'),proposal_norm=s.get('proposal'))
     else:row.update(stress=v['stress'],held=v['held'],score=v['score'][name],retry=int(d['retry']),decision_frame=v['frame'],extra_checked=name in v['extra'])
     rows.append(row)
  print(lab,len(rows));csvout(lab,rows)
 if full:assert (R/'swaps.json').exists()
 if (R/'swaps.json').exists():
  d=read(R/'swaps.json');rows=[]
  for tag in ('verification','program'):
   q=d[tag]
   for j,k in enumerate(q['ids']):
    for name,vals in q['arms'].items():
     rows.append(dict(dataset=tag,id=k,donor=q['ids'][j^1],gate_before=q['base'][j],mode=name,
      **{col:v[j]for col,v in vals.items()if v}))
  csvout('17_成对命题交换',rows)
 records=[]
 for key,expected in [('bench_native',1100),('bench_plus_clean',500),('bench_plus',2893),('basket',340),('loop',240),('loop_online',240),('constant',1280),('bridge_live',1632),('field_live',288),('u_live',384)]:
  lines0=lines(R/(key+'.jsonl'))
  if full:assert len(lines0)==expected,key
  for r in lines0:
   z=r['sim']
   t=dict(suite=key,id=r['id'],arm=r.get('mode')if key not in ('bench_native','bench_plus','bench_plus_clean')else r['tag'],
    group=r.get('group',''),seed=r.get('seed',r.get('episode',r.get('index'))),initial=z['initsha'],steps=z['steps'],
    ever=int(z['ever']),stable=int(z['stable']),ordered=int(z['ordered']),goals=z['goals'],first=z['first'],utc=r['utc'],lock=r['lock'])
   if key=='basket'and r['stage']=='order':
    t.update(ever=None,stable=None,ordered=None,goals=r['requested'],first=z['all_first'])
    i,j=r['requested'];f=z['all_first']
    t['ordered']=int(z['all_stable'][i]and z['all_stable'][j]and f[i]<f[j]and all(v is None for a,v in enumerate(f)if a not in (i,j)))
   records.append(t)
 assert len(records)==len({r['id']for r in records})
 print('all primary simulation records',len(records))
 csvout('18_全部实跑清单',records)
if __name__=='__main__':run('preview'not in sys.argv)
