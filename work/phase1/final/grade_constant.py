"""Score fixed environment programs in five actual branches. No imputation."""
from paired import *
from constant_plan import configs,jobs
import sys
def parse(preview=False):
 case={};expected={q['id']:q for q in jobs()}
 lock=sha(P/'lock_constant_trial.json')
 for r in lines(R/'constant.jsonl'):
  k=r['id'];assert k in expected and all(r[q]==t for q,t in expected[k].items()) and r['lock']==lock
  a=case.setdefault((r['key'],r['seed']),{});assert r['mode']not in a;a[r['mode']]=r
 if not preview:assert sum(map(len,case.values()))==len(expected)
 output=[]
 for k,a in case.items():
  if len(a)!=5:continue
  base=a['edit'];sim=base['sim'];trace=base['trace'];called=bool(base['diagnostics']);b=base['diagnostics']
  result={}
  for t,r in a.items():
   s=r['sim'];assert s['initsha']==sim['initsha'] and s['renderer']==sim['renderer']
   assert [(v['frame'],v['choice'])for v in trace]==[(v['frame'],v['choice'])for v in r['trace']]
   assert bool(r['diagnostics'])==called
   if called:
    assert [v['choice']for v in trace]==[2,0]
    assert np.max(abs(np.array(r['action'])-np.clip(b['positions'][t],-.026,.026)))<1.e-6
    assert all(np.max(abs(np.subtract(b['positions'][name],v)))<1.e-6 for name,v in r['diagnostics']['positions'].items())
   else:assert not s['ordered']
   result[t]=dict(id=r['id'],steps=s['steps'],success=s['ordered'],stable=s['stable'],ever=s['ever'],shift=r['action'])
  output.append(dict(**{g:base[g]for g in ['seed','case','group','key','rank']},init=sim['initsha'],called=called,paths=result,signals=b))
 if not preview:
  assert len(output)==256
  for cfg in configs():
   s=[v['signals']['write']for v in output if v['key']==cfg['key']and v['called']]
   if s:assert max(s)-min(s)<1.e-5
 return output
def score(rows,full):
 y=lambda t:np.array([r['paths'][t]['success']for r in rows],bool)
 primary=y('edit');seed=[r['seed']for r in rows];key=[r['key']for r in rows]
 out=dict(n=len(rows),called=sum(r['called']for r in rows),initials=len({r['init']for r in rows}),arms={},contrast={})
 for t in rows[0]['paths']:
  v=[r['paths'][t]for r in rows]
  out['arms'][t]=dict(success=int(y(t).sum()),stable=sum(i['stable']for i in v),ever=sum(i['ever']for i in v),budget=sum(i['success']and i['steps']<=520 for i in v),mean_steps=float(np.mean([i['steps']for i in v])))
  if t!='edit':
   q=paired(primary,y(t),key);q['seed_ci']=ci(primary*1.-y(t),seed)
   if full:q['seed_p']=paired(primary,y(t),seed)['cluster_p']
   out['contrast'][t]=q
 act=[r for r in rows if r['called']]
 if act:
  shift=lambda k:np.array([r['paths'][k]['shift']for r in act])
  out['shift_mm']={k:float(np.linalg.norm(shift(k)-shift('edit'),axis=1).mean()*1000)for k in ('raw','center','remote','fixed')}
  out['mean_internal']={k:np.mean([r['signals'][k]for r in act],axis=0).tolist()for k in ['proposal','prediction']}
 return out
def run(preview=False):
 rows=parse(preview)
 clean={(v['rank'],v['seed']):v for v in rows if v['group']=='clean'}
 metrics=read(R/'constant_calibration.json')
 out=dict(pairs=len(rows),blocks={},per_config={})
 for g in ['shifted','visual','object_change','clean','view','background','light','multi','appearance','layout','add']:
  selected=[r for r in rows if r['group']==g or g=='shifted' and r['group']!='clean' or g=='visual'and r['group']in ['background','view','light','multi','appearance']or g=='object_change'and r['group']in ['add','layout']]
  if not selected:continue
  block=score(selected,g in ['shifted','visual','object_change'])
  if g=='visual':
   pairs=[(r,clean[(r['rank'],r['seed'])])for r in selected if (r['rank'],r['seed'])in clean and r['init']==clean[(r['rank'],r['seed'])]['init']]
   block['matched']=dict(n=len(pairs),breaks=sum(c['paths']['raw']['success']and not a['paths']['raw']['success']for a,c in pairs),rescued=sum(c['paths']['raw']['success']and not a['paths']['raw']['success']and a['paths']['edit']['success']for a,c in pairs),hurt=sum(a['paths']['raw']['success']and not a['paths']['edit']['success']for a,c in pairs))
  out['blocks'][g]=block;print(g,len(selected),{k:v['success']for k,v in block['arms'].items()})
 for cfg in configs():
  cases=[r for r in rows if r['key']==cfg['key']]
  if cases:
   out['per_config'][cfg['key']]=dict(count=len(cases),cal=metrics[cfg['key']],success={k:sum(v['paths'][k]['success']for v in cases)for k in cases[0]['paths']})
 if not preview:save(R/'constant_pairs.json',rows);save(R/'constant_summary.json',out)
if __name__=='__main__':run('preview'in sys.argv)
