"""Portable, standard-library re-count. Does not run the original analysis, load tensors or call a network.
Run with Python 3.10+ from any directory. Keep plan, record and this file together.
"""
from pathlib import Path
import json,csv,sys,hashlib,itertools,collections,math
HERE=Path(__file__).resolve().parent
R=HERE/'record';P=HERE/'plan'
assert __debug__,"Run without -O to perform integrity checks"
def js(file):return json.loads(file.read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def log(name):
 with (R/(name+'.jsonl')).open(encoding='utf8')as f:
  for row in f:
   if row.strip():yield json.loads(row)
def distinct(rows,n):
 a=list(rows)
 q={v['id']:v for v in a}
 assert len(q)==len(a)==n,(len(a),len(q),n)
 return q
def outcome(t):
 s=t['sim']
 assert s['steps']>0 and s['stable']<=s['ever']and s['ordered']<=s['stable']
 assert not s['stable']or all(s['final'])
 if s['stable']and len(s['goals'])==2:
  j=next(j for j,g in enumerate(s['goals'])if g[0].lower()in ['turnon','in'])
  assert s['ordered']==(s['first'][j]<s['first'][1-j])
 if len(s['goals'])==1:assert s['ordered']==s['stable']
 return int(s['ordered'])
def compare(a,b):
 assert len(a)==len(b)
 w=sum(x and not y for x,y in zip(a,b));l=sum(y and not x for x,y in zip(a,b))
 n=w+l
 p=1. if not n else min(1.,2*sum(math.comb(n,k)for k in range(min(w,l)+1))/2**n)
 return dict(n=len(a),won=w,lost=l,net=sum(a)-sum(b),exact=p)
def main():
 trials={}
 for file in ('native','plus'):
  for x in js(P/('{}_jobs.json'.format(file))):
   assert x['id']not in trials
   trials[x['id']]=x
 assert len(trials)==4493
 rows=distinct(itertools.chain(log('bench_native'),log('bench_plus_clean'),log('bench_plus')),4493)
 lock=digest(P/'lock_main.json')
 sets=collections.defaultdict(dict)
 cases={r['id']:r['group']for q in ['plus','supplement']for r in js(P/(q+'.json'))}
 for uid,v in rows.items():
  assert all(v[k]==z for k,z in trials[uid].items())and v['lock']==lock
  first=uid.split('_')[0];block='f1'if first=='command'else first
  sets[block,v['scene'],v['case'],v['index']][v['tag']]=v
 cnt={'official':313,'clean':100,'f1':100,'repeat':264,'supp':160}
 out={}
 for block,N in cnt.items():
  group={k:q for k,q in sets.items()if k[0]==block}
  assert len(group)==N
  for k,q in group.items():
   assert len(q)==(11 if block=='f1'else 2 if block=='repeat'else 5)
   assert len({v['sim']['initsha']for v in q.values()})==1
   assert len({v['trace'][0]['frame']for v in q.values()})==1
  arms={name:[outcome(g[name])for g in group.values()]for name in next(iter(group.values()))}
  r=dict(n=N,success={m:sum(t)for m,t in arms.items()},versus_raw=compare(arms['main'],arms['raw']))
  print(block,N,r['success'])
  if block in ('official','repeat','supp'):
   counts=collections.Counter();by=collections.defaultdict(list)
   for (_,s,c,i),q in group.items():
    by[cases[c]].append(q)
    old=sets['clean',s,0,i]
    if cases[c]in ('layout','add')or old['main']['sim']['initsha']!=q['main']['sim']['initsha']:continue
    pre=outcome(old['raw']);a=outcome(q['main']);b=outcome(q['raw'])
    counts['n']+=1;counts['previous']+=pre;counts['raw']+=b;counts['main']+=a
    counts['broken']+=pre*(1-b);counts['rescued']+=pre*(1-b)*a;counts['hurt']+=b*(1-a)
   r['matched']=dict(counts)
   r['by']={k:dict(n=len(q),**{tag:sum(outcome(x[tag])for x in q)for tag in arms})for k,q in by.items()}
   print('same initial state',r['matched'])
  out[block]=r
 return out
def condition():
 live=distinct(itertools.chain(log('loop'),log('loop_online')),480)
 groups=collections.defaultdict(dict)
 for v in live.values():
  k=v.get('mode','reverse'if v['alternative']else'main')
  groups[v['episode'],v['stress']][k]=v
 assert len(groups)==120
 results=collections.Counter()
 for q in groups.values():
  assert len(q)==4 and len({v['sim']['initsha']for v in q.values()})==1
  assert len({v['gates'][0]['frame']for v in q.values()})==1
  a=q['main'];b=q['reverse'];assert a['retry']!=b['retry']
  for k,v in q.items():
   results[k]+=outcome(v)
   assert a['sim']['physical'][0]==v['sim']['physical'][0]
   if k in ('exchange','remote'):
    same=a if a['retry']==v['retry']else b
    assert outcome(v)==outcome(same)and same['sim']['steps']==v['sim']['steps']
    results[k+'_flipped']+=int(a['retry']!=v['retry'])
  for k,bit in [('never',False),('always',True),('opening',a['sim']['physical'][0]['aperture']<=.009)]:
   results[k]+=outcome(a if a['retry']==bit else b)
 print('loop',len(groups),dict(results))
 return dict(results)
def extra(name,n,base,arms):
 d=distinct(log(name),n);q=collections.defaultdict(dict)
 for v in d.values():
  key=(v['key'],v['seed'],v['stress'])
  assert v['mode']not in q[key]
  q[key][v['mode']]=v
 assert len(q)=={'bridge_live':768,'field_live':128,'u_live':160}[name]
 totals=collections.defaultdict(collections.Counter)
 for k,sub in q.items():
  a,b=sub[base],sub['opposite']
  assert len({r['sim']['initsha']for r in sub.values()})==1
  assert len({r['decision_frame']for r in sub.values()})==1
  for v in sub.values():
   assert a['sim']['diagnosis'][:1]==v['sim']['diagnosis'][:1]
   assert [(h['choice'],h['frame'])for h in v['trace'][:2]]==[(h['choice'],h['frame'])for h in a['trace'][:2]]
  if not a['gate']:assert all(not outcome(v)for v in sub.values())
  else:assert a['retry']!=b['retry']
  s=(a['gate']['tri']if name=='bridge_live'else a['gate'])if a['gate']else {}
  for group in ['all','clean'if a['group']=='clean'else'novel']:
   t=totals[group];t['n']+=1;t['calls']+=int(bool(s))
   for arm in arms+['never','always']:
    retry=(arm=='always'if arm in ('always','never')else s[arm]<=0)if s else False
    r=a if a['retry']==retry else b
    t[arm]+=outcome(r)
    if arm in sub:
     u=sub[arm];assert u['retry']==retry and outcome(u)==outcome(r) and u['sim']['steps']==r['sim']['steps']
  for mode in sub:
   if mode not in [base,'opposite']:assert mode in arms
 print(name,{k:dict(v)for k,v in totals.items()})
 return totals
def constant():
 rows=distinct(log('constant'),1280)
 g=collections.defaultdict(dict)
 for v in rows.values():g[v['key'],v['seed']][v['mode']]=v
 groups=collections.defaultdict(collections.Counter)
 assert len(g)==256
 for key,arms in g.items():
  assert len(arms)==5
  assert len({v['sim']['initsha']for v in arms.values()})==1
  assert len({tuple((j['frame'],j['choice'])for j in v['trace'])for v in arms.values()})==1
  u=arms['raw']['group']
  for tag in [u,'all']+(['shifted']if u!='clean'else[]):
   t=groups[tag];t['n']+=1
   for k,v in arms.items():t[k]+=outcome(v)
 print('constant shifted',dict(groups['shifted']))
 return groups
def basket():
 v=distinct(log('basket'),340);sel=js(P/'basket_plan.json')
 assert sorted(v)==sorted(q['id']for q in sel)
 out=collections.Counter();items=collections.defaultdict(list)
 for a in sel:
  r=v[a['id']];assert all(r[k]==x for k,x in a.items())
  assert r['lock']==digest(P/'lock_basket.json')
  if a['stage']=='single':out['single']+=outcome(r);continue
  items[a['stage'],a['index']].append(r)
  if a['stage']=='pair':out['pair_'+a['mode']]+=outcome(r)
  else:
   s=r['sim'];i,j=r['requested'];f=s['all_first'];z=s['all_stable']
   out['order']+=int(z[i]and z[j]and f[i]<f[j]and all(not w for k,w in enumerate(f)if k not in [i,j]))
 assert len(items)==60
 for k,g in items.items():
  assert len(g)==(12 if k[0]=='order'else 4)
  assert len({(r['sim']['initsha'],r['trace'][0]['frame'])for r in g})==1
 print('basket',dict(out))
 return dict(out)
def ranks(ys,x):
 assert len(ys)==len(x)
 high=[v for k,v in zip(ys,x)if k=='1'];low=[v for k,v in zip(ys,x)if k=='0']
 auc=sum(int(a>b)+.5*(a==b)for a in high for b in low)/(len(low)*len(high))
 ba=.5*(sum(z>0 for z in high)/len(high)+sum(z<=0 for z in low)/len(low))
 return dict(positive=len(high),negative=len(low),unknown=len(x)-len(low)-len(high),auc=auc,ba=ba)
def real(suffix):
 tags={'a':'blind_review','b':'wrist_blind','c':'u_blind'}
 files={'a':'prospective_hand','b':'wrist_test_output','c':'u_holdout'}
 with (P/(tags[suffix]+'.tsv')).open(encoding='utf-8-sig')as f:y=[r['held']for r in csv.DictReader(f,delimiter='\t')]
 assert len(y)==200 and set(y)==set(['1','0','?'])
 q=js(R/(files[suffix]+'.json'))
 if suffix=='a':p={'C':q['scores']['local_gate'],'external':js(R/'prospective_cam.json')['scores']['blind']}
 if suffix=='b':p={'C':q['legacy']['scores']['local_gate'],'W':q['outputs']['auto_gate'],'alternate':js(R/'wc_output.json')['values']}
 if suffix=='c':p={'C':q['c'],'U':q['base_rise'],'unsup':q['base_unsup']}
 r={str(k):ranks(y,x)for k,x in p.items()}
 print('DROID',suffix,r);return r
def grips():
 out={}
 for k in ['confirm_cup','confirm_pan','challenge_cup','challenge_pan']:
  q=js(R/(k+'.json'))
  x=q['pred']['gate05']if k.startswith('confirm_')else q['values']['gate']
  y=q['labels'];n=sum((v>0)==bool(r)for v,r in zip(x,y))
  out[k]=dict(n=len(y),correct=n)
 print('grips',out);return out
def run():
 manifest=HERE.parent/'manifest.sha256'
 if manifest.exists():
  rows=manifest.read_text(encoding='utf8').splitlines()
  for item in rows:
   sig,file=item.split('  ',1)
   p=(HERE.parent/file).resolve()
   assert p.is_relative_to(HERE.parent.resolve())and digest(p)==sig,file
  print('verified',len(rows),'entries')
 tests={'main':main,'loop':condition,'grips':grips,
   'bridge':lambda:extra('bridge_live',1632,'protected',['protected','remote','direct','raw','visual']),
   'field':lambda:extra('field_live',288,'protected',['protected','direct','remote','raw','auto','visual']),
   'real-to-sim':lambda:extra('u_live',384,'raw',['raw','mapped','C','remote','swap','threshold','wrong']),
   'a':lambda:real('a'),'b':lambda:real('b'),'c':lambda:real('c'),'constant':constant,'basket':basket}
 report={k:tests[k]()for k in sys.argv[1:]or tests}
 if not sys.argv[1:]:
  lock=R/'independent_counts.json'
  if lock.exists():assert js(lock)==report
  print('All consistency checks passed.')
 return report
if __name__=='__main__':run()
