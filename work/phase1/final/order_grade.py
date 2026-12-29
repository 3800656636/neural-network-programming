"""Command-counterfactual audit on paired initial states, after looking at F1 success counts."""
from board import *
def summary():
 data,_=found('native',True)
 raw={q['id']:q for q in data}
 by=collections.defaultdict(dict)
 rows=lines(R/'order_checks.jsonl')
 assert len(rows)==len({r['id']for r in rows})==200
 for q in rows:
  tag=q['tag'];j=raw[q['id']]
  assert tag in ['main','swap']and q['verified']and q['start']==j['sim']['initsha']and q['steps']==j['sim']['steps']
  seq=intended(j);u,v=[r['choice']for r in j['trace']]
  assert [u,v]==seq and u==2 and v+1==q['queried']
  a=q['order'];e=q['stable'];i=q['queried']
  ok=bool(e[0]and e[i]and a[0]<a[i])
  assert q['actual']==ok and q['exclusive']==bool(ok and a[3-i] is None)
  if tag=='main':assert ok==j['sim']['ordered']
  by[(j['scene'],j['index'])][tag]=q
 assert len(by)==100 and all(set(g)=={'main','swap'}for g in by.values())
 report={}
 for k in ['all','pot','fry']:
  sample=[g for (scene,_),g in by.items()if k in ('all',scene)]
  for g in sample:
   assert len({r['start']for r in g.values()})==1
   # The motion prior to the second instruction must also be identical.
   for t in (0,1):
    assert len({raw[r['id']]['trace'][t]['frame']for r in g.values()})==1
  rev=[r for r in data if r['tag']=='reverse'and k in ('all',r['scene'])]
  score=lambda r:int(r['sim']['stable']and r['sim']['first'][0]>r['sim']['first'][1])
  report[k]=dict(paired=len(sample),same_command_frames=len(sample),reverse_requested=sum(map(score,rev)),reverse_orig=sum(r['sim']['ordered']for r in rev))
  for v in ('actual','exclusive'):
   a=[g['main'][v]for g in sample];b=[g['swap'][v]for g in sample]
   count=sum(x and y for x,y in zip(a,b))
   report[k][v]=dict(main=sum(a),swap=sum(b),both=count,at_least_one=sum(x or y for x,y in zip(a,b)),both_wilson=wilson(count,len(a)))
  print(k,report[k]['actual'],report[k]['exclusive'],flush=True)
 save(R/'order_summary.json',report)
if __name__=='__main__':summary()
