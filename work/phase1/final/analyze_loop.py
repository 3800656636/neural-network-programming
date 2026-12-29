"""Compare paired simulator branches. Counterfactual rows require actually observed identical histories."""
from paired import *
import sys
modes=['exchange','remote','same','rotate','random']
def review(limit=False):
 lk=sha(P/'lock_loop.json')
 d=lines(R/'loop.jsonl');assert all(r['lock']==lk for r in d)
 index={(r['episode'],r['stress'],r['alternative']):r for r in d}
 assert len(index)==len(d)
 live=lines(R/'loop_online.jsonl');byid={r['id']:r for r in live}
 assert len(byid)==len(live)
 if live:assert all(r['lock']==sha(P/'lock_live.json')for r in live)
 data=[];bad=[];skip=[];matches=[]
 for ep in range(69230,69290):
  for j in range(2):
   a=index.get((ep,j,False));b=index.get((ep,j,True))
   if not (a and b):
    if not limit:raise ValueError((ep,j))
    continue
   assert a['id']!=b['id']
   init=a['sim']['initsha']
   assert init==b['sim']['initsha']
   if j and (ep,0,False)in index:assert init==index[(ep,0,False)]['sim']['initsha']
   if not a['gates']:
    assert not b['gates']and not b['sim']['stable']and not a['sim']['stable']
    skip.append(a['id']);continue
   check=[a['trace'][0]['frame']==b['trace'][0]['frame'],a['gates'][0]['frame']==b['gates'][0]['frame'],
      abs(a['gates'][0]['gate']-b['gates'][0]['gate'])<1e-5,a['sim']['physical'][0]==b['sim']['physical'][0],a['retry']!=b['retry']]
   if not all(check):bad.append((ep,j,check));continue
   v=a['gates'][0];u=a['sim']['physical'][0]
   br=dict(main=a['retry'],reverse=b['retry'],never=False,always=True,aperture=u['aperture']<=.009,oracle=not u['held'])
   for k in modes:br[k]=v[k][0]>=.5
   paths={k:(a if retry==a['retry'] else b)for k,retry in br.items()}
   for k in ['exchange','remote']:
    r=byid.get(f'causal_{ep}_{j}_{k}')
    if not r:continue
    hx=r['gates'][0]if r['gates']else{}
    z=paths[k]
    check=dict(init=r['sim']['initsha']==init,rgb=hx.get('frame')==v['frame'],value=abs(hx.get('gate',-1.)-v[k][0])<1.e-5,
       physical=r['sim']['physical'][:1]==a['sim']['physical'][:1],branch=r['retry']==br[k],steps=z['sim']['steps']==r['sim']['steps'],result=r['sim']['stable']==z['sim']['stable'])
    matches.append(dict(id=r['id'],mode=k,**check));paths['live_'+k]=r
   second=paths['always'];y2=second['sim']['physical'][1]if len(second['gates'])>1 else None
   item=dict(episode=ep,j=j,id=a['id'],init=init,rgb=v['frame'],first_held=u['held'],aperture=u['aperture'],first_gate=v['gate'],
     second_held=y2['held']if y2 else None,second_gate=second['gates'][1]['gate']if y2 else None,
     gates={k:v[k][0]for k in modes},path={k:dict(retry=q['retry'],steps=q['sim']['steps'],success=q['sim']['stable'],ever=q['sim']['ever'],id=q['id'])for k,q in paths.items()})
   data.append(item)
 if not limit:assert not skip and not bad and len(data)==120,(len(data),skip,bad)
 out=dict(missing=skip,nonmatched=bad,pairs=len(data),initials=len(set(x['init']for x in data)),
          live=len(live),checks={w:sum(not m[w]for m in matches)for w in ('init','rgb','value','physical','branch','steps','result')},groups={})
 if not data:return
 for key,pattern in [('all',None),('standard',0),('shift',1)]:
  rows=[r for r in data if pattern is None or r['j']==pattern]
  if not rows:continue
  ep=[r['episode']for r in rows];y=np.array([r['first_held']for r in rows])
  f=lambda k,u:np.array([r['path'][k][u]for r in rows])
  a=f('main','success')
  stats=dict(n=len(rows),arms={},contrasts={},decisions=cls(y,[.5-r['first_gate']for r in rows],ep,True))
  alt=[r for r in rows if r['second_held']is not None]
  stats['second']=cls([r['second_held']for r in alt],[.5-r['second_gate']for r in alt])
  for k in sorted(set.intersection(*(set(r['path'])for r in rows))):
   s=f(k,'success');r=f(k,'retry');dur=f(k,'steps')
   stats['arms'][k]=dict(success=int(s.sum()),ever=int(f(k,'ever').sum()),frac=float(s.mean()),retry=int(r.sum()),
     changed=int((r!=f('main','retry')).sum()),branch_correct=int((~r==y).sum()),steps=float(dur.mean()),median=int(np.median(dur)),
     shortest=int(dur.min()),max=int(dur.max()),interval=ci(s,ep),steps_per_success=float(dur.sum()/max(1,s.sum())))
   if k!='main':stats['contrasts'][k]=paired(a,s,ep)
  h_adjust({k:stats['contrasts'][k]for k in ['never','reverse','exchange']})
  rate=f('main','retry').mean()
  stats['matched_random_expected']=float(((1-rate)*f('never','success')+rate*f('always','success')).mean())
  stats['no_object_saved']=int((~y&a&~f('never','success')).sum())
  stats['holding_lost_by_retry']=int((y&a&~f('always','success')).sum())
  out['groups'][key]=stats
  print(key,len(rows),'first',stats['decisions']['correct'],'outcomes',{k:q['success']for k,q in stats['arms'].items()},'random',round(stats['matched_random_expected'],3),'avoid',stats['holding_lost_by_retry'])
 print('bad first states',out['nonmatched'][:3],'dropped commands',len(skip),'extra online',out['live'],out['checks'])
 if not limit:
  save(R/'loop_summary.json',out);save(R/'loop_pairs.json',data)
if __name__=='__main__':review('preview' in sys.argv)

