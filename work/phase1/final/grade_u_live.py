"""No branch is scored by simulation-as-a-model. Reuse only after exact prefix checks."""
from u_cards import *
from grade_field import check_pair
from paired import *
def collect(preview=False):
 lock=sha(P/'lock_u_exec.json')
 raw=lines(R/'u_live.jsonl');lookup={v['id']:v for v in jobs()};by={}
 for v in raw:
  k=v['id'];assert k not in by and v['lock']==lock
  assert all(v[n]==q for n,q in lookup[k].items())
  by[k]=v
 if not preview:assert len(by)==len(lookup)
 complete=[]
 for r in jobs():
  if r['mode']!='raw':continue
  prefix=r['id'].removesuffix('raw')
  if r['id']not in by or prefix+'opposite'not in by:continue
  a,b=by[r['id']],by[prefix+'opposite']
  check_pair(a,b,True)
  g=a['gate'];first=a['sim']['diagnosis'][0]if g else None
  if g:
   assert set(g)==set(SC) and a['retry']==(g['raw']<=0)
   u=dict(**g,opposite=1. if a['retry']else -1.,never=1.,always=-1.,aperture=first['aperture']-.009,oracle=1. if first['held']else -1.)
  else:
   assert not(a['sim']['ordered']or b['sim']['ordered'])
   u={k:None for k in [*SC,'opposite','never','always','aperture','oracle']}
  paths={};audit=[]
  for tag,score in u.items():
   retry=bool(g and score<=0)
   src=a if retry==a['retry']else b
   if tag in ('swap','remote','C','mapped')and prefix+tag in by:
    obs=by[prefix+tag];check_pair(a,obs,False)
    assert obs['retry']==retry and all(src['sim'][k]==obs['sim'][k]for k in ['ordered','stable','first','ever','steps','diagnosis'])
    audit.append(tag)
   v=src['sim']
   paths[tag]=dict(success=v['ordered'],steps=v['steps'],stable=v['stable'],ever=v['ever'],id=src['id'],retry=retry)
  complete.append(dict(**r,paths=paths,init=a['sim']['initsha'],frame=a['decision_frame'],held=first['held']if g else None,
                        called=bool(g),score=u,physical=first,effect=a['effect'],extra=audit))
 if not preview:assert len(complete)==160 and sum(len(z['extra'])for z in complete)==64
 return complete,len(by)
def report(rows,full):
 if not rows:return
 u=[q for q in rows if q['called']]
 seed=[q['seed']for q in rows];group=[q['group']for q in rows]
 vals=lambda branch,k:np.array([v['paths'][branch][k]for v in rows])
 ref=vals('raw','success')
 out=dict(n=len(rows),called=len(u),initials=len({q['init']for q in rows}),arms={},contrast={})
 for tag in rows[0]['paths']:
  s=vals(tag,'success');w=vals(tag,'steps');r=vals(tag,'retry')
  a=dict(success=int(s.sum()),budget=int(sum(s&(w<=520))),ever=int(sum(vals(tag,'ever'))),stable=int(sum(vals(tag,'stable'))),mean=float(w.mean()),retry=int(sum(r)),changed=int((r!=vals('raw','retry')).sum()))
  if u:a['cls']=cls([v['held']for v in u],[v['score'][tag]for v in u],[v['seed']for v in u],full)
  out['arms'][tag]=a
  if full and tag!='raw':
   t=paired(ref,s,seed);t.update(context_ci=ci(ref*1.-s,group));out['contrast'][tag]=t
 if full:
  h_adjust({k:out['contrast'][k]for k in ('swap','remote','never','always','C','mapped')})
  out['mapped_wrong']=paired(vals('mapped','success'),vals('wrong','success'),seed)
  out['mapped_threshold']=paired(vals('mapped','success'),vals('threshold','success'),seed)
 if u:
  out['causal']={k:{s:float(np.mean([abs(v['effect'][k][s])for v in u]))for s in ['rise_mm','visual']}for k in u[0]['effect']}
 return out
def run(preview=False):
 rows,n=collect(preview)
 a=dict(records=n,cases=len(rows),extra=sum(len(v['extra'])for v in rows),blocks={})
 for name in ['all','novel','normal','stress']+[v['group']for v in cards()]:
  sub=[v for v in rows if name=='all'or(name=='novel'and v['group']!='clean')or (name in ('normal','stress')and v['stress']==int(name=='stress'))or v['group']==name]
  b=report(sub,len(sub)>=20 and not preview)
  if not b:continue
  a['blocks'][name]=b
  print(name,len(sub),{k:b['arms'][k]['success']for k in ['raw','C','mapped','threshold','swap','remote','never','always']})
 if not preview:save(R/'u_live_pairs.json',rows);save(R/'u_live_summary.json',a)
if __name__=='__main__':run('preview'in sys.argv)
