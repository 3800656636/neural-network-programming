"""Verify post-lift branch replay and grade original/unlabeled matched DROID-to-LIBERO gates."""
from paired import *
from field_cards import cards,runs
from analyze_bridge import check
import sys
def readcases(preview=False):
 raw=lines(R/'field_live.jsonl');out={};lookup={r['id']:r for r in runs()};lock=sha(P/'lock_field_run.json')
 for r in raw:
  k=r['id'];assert k not in out and k in lookup and all(r[s]==v for s,v in lookup[k].items())
  assert lock==r['lock'];out[k]=r
 if not preview:assert len(out)==len(lookup)
 names=['raw','auto','direct','visual','protected','remote','reverse','exposed','rotate','intercept','swap','same','swap_remote']
 ans=[]
 for k,s in lookup.items():
  if k not in out or s['mode']!='protected':continue
  a=out[k];base=k.removesuffix('protected');b=out.get(base+'opposite')
  if not b:continue
  check_pair(a,b,True)
  t=a['gate'];first=a['sim']['diagnosis'][0]if t else None
  if t:
   assert sorted(t)==sorted(names)
   assert a['retry']==(t['protected']<=0)
   score=dict(**t,opposite=-1. if t['protected']>0 else 1.,always=-1.,never=1.,oracle=1. if first['held']else -1.,aperture=first['aperture']-.009)
  else:
   assert not (a['sim']['ordered']or b['sim']['ordered'])
   score={k:None for k in names+['opposite','always','never','oracle','aperture']}
  paths={};saw=[]
  for tag,number in score.items():
   go=bool(t and number<=0)
   source=a if go==a['retry']else b
   if tag in ['remote','raw']and base+tag in out:
    r=out[base+tag];check_pair(a,r,False)
    assert r['retry']==go and all(r['sim'][g]==source['sim'][g]for g in ['ordered','stable','steps','diagnosis','first','ever'])
    saw.append(tag)
   paths[tag]=dict(success=source['sim']['ordered'],ever=source['sim']['ever'],stable=source['sim']['stable'],steps=source['sim']['steps'],retry=go,id=source['id'])
  ans.append(dict(**s,init=a['sim']['initsha'],frame=a['decision_frame'],called=bool(t),held=first['held']if t else None,score=score,paths=paths,audit=saw))
 if not preview:assert len(ans)==128 and sum(len(i['audit'])for i in ans)==32
 return ans,len(raw)
def check_pair(a,b,opp):
 assert a['sim']['initsha']==b['sim']['initsha'] and a['sim']['renderer']==b['sim']['renderer']
 assert a['decision_frame']==b['decision_frame']and a['sim']['diagnosis'][:1]==b['sim']['diagnosis'][:1]
 assert [(v['frame'],v['choice'])for v in a['trace'][:2]]==[(v['frame'],v['choice'])for v in b['trace'][:2]]
 if a['gate']:
  assert all((x>0)==(b['gate'][n]>0)for n,x in a['gate'].items())
  if opp:assert a['retry']!=b['retry']
 else:assert not b['gate']
def report(rows,extra=False):
 if not rows:return None
 used=[v for v in rows if v['called']];key=[v['seed']for v in rows];groups=[v['group']for v in rows]
 d=dict(n=len(rows),called=len(used),initials=len(set(v['init']for v in rows)),arms={},contrast={},intervene={})
 vals=lambda name,k:np.array([r['paths'][name][k]for r in rows])
 base=vals('protected','success')
 for name in rows[0]['paths']:
  success=vals(name,'success');t=vals(name,'steps')
  o=dict(success=int(sum(success)),ever=int(sum(vals(name,'ever'))),stable=int(sum(vals(name,'stable'))),retry=int(sum(vals(name,'retry'))),
    budget=int(sum(success&(t<=520))),changed=int(sum(vals('protected','retry')!=vals(name,'retry'))),mean=float(t.mean()))
  if used:o['cls']=cls([v['held']for v in used],[v['score'][name]for v in used],[v['seed']for v in used],extra)
  d['arms'][name]=o
  if name!='protected'and extra:
   p=paired(base,success,key);p['context_ci']=ci(base*1.-success,groups);d['contrast'][name]=p
 if extra:
  for name in ['swap','same','swap_remote']:
   d['intervene'][name]=dict(changed=int(sum(vals('raw','retry')!=vals(name,'retry'))),contrast=paired(vals('raw','success'),vals(name,'success'),key))
  h_adjust({k:d['contrast'][k]for k in ['remote','raw','direct','never','always']})
 return d
def run(preview=False):
 cases,n=readcases(preview)
 a=dict(records=n,pairs=len(cases),extra=sum(len(r['audit'])for r in cases),blocks={})
 col=['protected','direct','raw','auto','remote','swap','never','always','visual']
 for g in ['all','novel','normal','stress']+[c['group']for c in cards()]:
  rows=[r for r in cases if g=='all'or (g=='novel'and r['group']!='clean')or(g in ['normal','stress']and r['stress']==int(g=='stress'))or r['group']==g]
  d=report(rows,g in ['all','novel','normal','stress']and not preview)
  if not d:continue
  a['blocks'][g]=d
  print(g,d['n'],{k:d['arms'][k]['success']for k in col})
 if not preview:save(R/'field_pairs.json',cases);save(R/'field_summary.json',a)
if __name__=='__main__':run('preview'in sys.argv)

