"""Verified per-trial aggregation of simulation records. There is one role string per command.
Reported uncertainty refers to the attempted cards and listed resampling units, not new tasks."""
from paired import *
import sys,csv,collections,re
meta={r['id']:r for f in ['plus','supplement']for r in read(P/(f+'.json'))}
expected={'pot':[2,0],'fry':[2,1],'k4':[0,1]}
def bare(x):
 p=x['id'].split('_')[0];return 'f1'if p=='command'else p
def intended(x):
 z=expected[x['scene']]
 if x['tag']=='reverse':return z[::-1]
 if x['tag']=='swap':return [2,1-z[1]]
 return z
def card(x):
 k=x['case'];s=x['scene'];p=bare(x)
 q=meta.get(k,{});g=q.get('group',p)
 if not k:label=s+'_'+str(x['index'])
 elif k>=10000:label=g+'_'+str(q['material'])
 else:label=q['name'][len(task(plus,s).stem):]
 return g,label
def typ(x):
 choices=[q['choice'] for q in x['trace']];r=x['sim']
 if r['ordered']:return 'ok'
 if choices!=intended(x):return 'decode'
 if r['stable']:return 'order'
 if r['ever']:return 'unstable'
 p=r['first']
 if all(v is None for v in p):return 'none'
 if all(v is not None for v in p):return 'disjoint'
 return 'only_'+r['goals'][next(j for j,v in enumerate(p)if v is not None)][0]
def found(d,settled=False):
 lk=sha(P/'lock_main.json')
 jobs={j['id']:j for j in read(P/f'{d}_jobs.json')}
 data=[];done=set();byid={}
 for path in sorted(R.glob(f'bench_{d}*.jsonl')):
  for x in lines(path):
   v=x['id'];assert v not in done and x['lock']==lk and v in jobs,(path,v)
   assert all(x[k]==val for k,val in jobs[v].items())
   assert x['sim']['ordered']<=x['sim']['stable']<=x['sim']['ever']
   assert x['sim']['steps']>0
   byid[v]=x;done.add(v)
 if settled:assert len(jobs)==len(done),list(set(jobs)-done)[:5]
 for v in jobs:
  if v in byid:data.append(byid[v])
 return data,dict(planned=len(jobs),recorded=len(done),missing=[k for k in jobs if k not in done])
def paired_sets(data):
 groups=collections.defaultdict(dict)
 for x in data:
  pid=(bare(x),x['scene'],x['case'],x['index'])
  assert x['tag']not in groups[pid]
  groups[pid][x['tag']]=x
 audits=dict(firstframes=0,initial=0,aim_photos=0,health=[],source_pose=0,renderer=0)
 for pid,arm in groups.items():
  for k,f in [('initial',lambda r:r['sim']['initsha']),('firstframes',lambda r:r['trace'][0]['frame']),('renderer',lambda r:json.dumps(r['sim']['renderer']))]:
   if len({f(r)for r in arm.values()})>1:audits[k]+=1;audits['health'].append([k,pid])
  ex=[t for s,a in arm.items()if s in ['main','raw','fixed','misplaced','wrist']for t in a['trace']if 'aim'in t]
  if len({v['aim']['cameras']for v in ex})>1:audits['aim_photos']+=1;audits['health'].append(['approach',pid])
  if len(ex)>1:
   a=np.array([z['aim']['signals']['teacher']for z in ex])
   if abs(a-a[0]).max()>1.e-6:audits['source_pose']+=1
 return list(groups.values()),audits
def groupstats(arms,detail=True):
 parts=sorted(set.intersection(*(set(x)for x in arms)))
 a=[x['main']for x in arms];n=len(a)
 init=[r['sim']['initsha']for r in a]
 cardid=[card(x)[1]for x in a]
 out=dict(n=n,inits=len(set(init)),firstframes=len(set(x['trace'][0]['frame']for x in a)),cards=len(set(cardid)),arms={},contrast={})
 ok=lambda tag:[x[tag]['sim']['ordered']for x in arms]
 for tag in parts:
  rows=[x[tag]for x in arms];s=[x['sim']for x in rows]
  q=dict(ordered=sum(r['ordered']for r in s),stable=sum(r['stable']for r in s),ever=sum(r['ever']for r in s),
      within520=sum(r['ordered']and r['steps']<=520 for r in s),max_steps=max(r['steps']for r in s),mean=float(np.mean([r['steps']for r in s])),
      ordered_rate=float(np.mean(ok(tag))),fails=dict(collections.Counter(typ(x)for x in rows)),
      choices=dict(collections.Counter('/'.join(str(t['choice'])for t in x['trace'])for x in rows)),
      hit=sum([t['choice']for t in x['trace']]==intended(x)for x in rows))
  q.update(wilson=wilson(q['ordered'],n))
  out['arms'][tag]=q
  if tag!='main':
   v=paired(ok('main'),ok(tag),cardid)
   if detail:
    d=np.array(ok('main'),float)-ok(tag)
    v['init_ci']=ci(d,init)
   out['contrast'][tag]=v
 out['contrast']=h_adjust(out['contrast'])
 if detail:
  signals=[t['aim']['signals'] for r in a for t in r['trace']if 'aim'in t]
  if signals:
   res=np.array([s['residual']for s in signals])*1000
   out['feedback']=dict(n=len(res),mean_target_residual_mm=res.mean(0).tolist(),median_target_residual_mm=np.median(res,axis=0).tolist(),
    mean_write_norm_ratio=float(np.mean([s['write_frac']for s in signals])),
    mean_change5=float(np.mean([s['change5']for s in signals])),
    mean_change_prediction=float(np.mean([s['changeP']for s in signals])),
    saturate=sum(s['write_frac'][0]>.54999 for s in signals),
    raw_to_teacher_mm=float(np.mean([np.linalg.norm(np.subtract(s['raw'],s['teacher']))*1000 for s in signals])))
 return out
def relative(L,clean):
 counts=collections.Counter();dd=[];p=[];c=[];units=[]
 for x in L:
  a=x['main'];s=a['scene'];i=a['index']
  if (s,i)not in clean or 'raw'not in x:continue
  old=clean[s,i]
  if old['main']['sim']['initsha']!=a['sim']['initsha']:continue
  if card(a)[0]in ['add','layout']:continue
  m=int(a['sim']['ordered']);b=int(x['raw']['sim']['ordered'])
  om=int(old['main']['sim']['ordered']);ob=int(old['raw']['sim']['ordered'])
  counts['matched']+=1
  counts['original_main']+=om;counts['original_raw']+=ob
  counts['altered_main']+=m;counts['altered_raw']+=b
  counts['raw_break']+=ob and not b
  counts['rescued']+=ob and not b and m
  counts['rescued_both_clean']+=ob and om and not b and m
  counts['new_failure']+=b and not m
  counts['raw_survived_main_lost']+=ob and b and not m
  counts['still_lost']+=ob and not b and not m
  counts['clean_bad_already']+=not ob and not b and m
  counts['same_image']+=a['trace'][0]['frame']==old['main']['trace'][0]['frame']
  dd.append((m-b)-(om-ob));p.append(m-om);c.append(b-ob);units.append(a['sim']['initsha'])
 if not dd:return None
 counts=dict(counts)
 counts.update(n_init=len(set(units)),difference_in_differences=float(np.mean(dd)),did_init_ci=ci(dd,units),
   raw_drop=float(-np.mean(c)),main_drop=float(-np.mean(p)))
 return counts
def classify(pool,settled):
 data,coverage=found(pool,settled);groups,checks=paired_sets(data)
 out=dict(coverage=coverage,audit=checks,blocks={})
 nplans={'f1':11,'clean':5,'official':5,'repeat':2,'supp':5}
 full=[a for a in groups if 'main'in a and len(a)==nplans[bare(a['main'])]]
 clean={(a['main']['scene'],a['main']['index']):a for a in full if bare(a['main'])=='clean'}
 for p in nplans:
  subset=[x for x in full if bare(x['main'])==p]
  if not subset:continue
  if p=='f1':S=['pot','fry']
  else:S=['pot','k4']
  box=out['blocks'][p]={}
  for s in ['all',*S]:
   a=[u for u in subset if s=='all'or u['main']['scene']==s]
   if not a:continue
   b=box[s]={}
   for typ0 in ['all',*sorted({card(u['main'])[0]for u in a}if p not in ['f1','clean']else [])]:
    ls=[u for u in a if typ0=='all'or card(u['main'])[0]==typ0]
    r=b[typ0]=groupstats(ls,typ0=='all')
    if p not in ('f1','clean'):r['loss']=relative(ls,clean)
    if typ0=='all':
     print(pool,p,s,r['n'],{k:l['ordered']for k,l in r['arms'].items()})
 print('audit',pool,coverage['recorded'],coverage['planned'],str(checks)[:220],flush=True)
 if settled:
  assert not any(checks[k]for k in ['initial','firstframes','renderer'])
  assert sum(len(a)for a in full)==len(data)
  save(R/f'board_{pool}.json',out)
 return out
if __name__=='__main__':
 for pool in ('native','plus'):classify(pool,'preview'not in sys.argv)

