"""Official pair and same-start counterfactual tasks. All comparisons from actual rollouts."""
from paired import *
from basket_plan import jobs
import sys
def criterion(record,wanted):
 y=record['sim']
 a,b=wanted
 first=y['all_first'];at_end=y['all_stable']
 order=first[a]is not None and first[b]is not None and first[a]<first[b]
 keep=at_end[a] and at_end[b]
 no_extra=all(first[i]is None for i in range(4)if i not in (a,b))
 return bool(order and keep and no_extra)
def info(row):
 requested=row['requested'];decoded=[x['choice']for x in row['trace']];sim=row['sim']
 first=sim['all_first']
 hit=decoded==requested
 stable=sim['all_stable']
 grasp=sim['grasp']
 yes=sim['ordered']if row['stage']!='order'else criterion(row,requested)
 k=requested[0];j=requested[-1]
 if row['stage']=='pair':
  assert bool(stable[0]and stable[1])==sim['stable']
  assert sim['ordered']==bool(sim['stable']and first[0]<first[1])
 return dict(id=row['id'],stage=row['stage'],index=row['index'],key=row['key'],mode=row['mode'],requested=requested,decoded=decoded,success=yes,
   command_ok=hit,held_pair=bool(stable[k]and stable[j]),first_sustained=stable[k],second_sustained=stable[j],any_first=first[k]is not None,any_second=first[j]is not None,
   initial=sim['initsha'],steps=sim['steps'],official_ever=sim['ever']if row['stage']!='order'else None,
   initial_image=row['trace'][0]['frame'],second_image=row['trace'][1]['frame']if len(row['trace'])==2 else None,
   both_decoded=len(decoded)==2 and max(decoded)<4,grasp=grasp)
def tables(rows):
 ys=lambda k:np.array([r[k]for r in rows],bool)
 d=dict(n=len(rows),successful=int(sum(ys('success'))),exact_calls=int(sum(ys('command_ok'))),unconditional=int(sum(ys('held_pair'))),
  kept_first=int(sum(ys('first_sustained'))),kept_second=int(sum(ys('second_sustained'))),once_first=int(sum(ys('any_first'))),once_second=int(sum(ys('any_second'))),
  under520=sum(r['success']and r['steps']<=520 for r in rows),mean=float(np.mean([r['steps']for r in rows])),max=max(r['steps']for r in rows))
 if rows[0]['stage']!='order':d['official_ever']=int(sum(ys('official_ever')))
 d['seed_ci']=ci(ys('success'),[r['index']for r in rows])
 return d
def summarize(preview=False):
 planned=jobs();keys={q['id']:q for q in planned};raw=lines(R/'basket.jsonl')
 d={};lock=sha(P/'lock_basket.json')
 for a in raw:
  k=a['id'];assert k in keys and k not in d and a['lock']==lock
  assert all(a[name]==v for name,v in keys[k].items());d[k]=a
 if not preview:assert len(planned)==len(d)
 cells=[info(r)for r in raw]
 out=dict(n=len(cells),singles={},pair={},order={},contrast={})
 for obj in ['all','soup','cheese','tomato','ketchup']:
  r=[i for i in cells if i['stage']=='single'and(obj=='all'or i['key']==obj)]
  if r:out['singles'][obj]=tables(r)
 pair={}
 for r in cells:
  if r['stage']=='pair':pair.setdefault(r['index'],{})[r['mode']]=r
 ok=[r for r in pair.values()if len(r)==4]
 if ok:
  assert all(len({(v['initial'],v['initial_image'])for v in q.values()})==1 for q in ok)
  a=[r['write']['success']for r in ok]
  for tag in ['write','off','wrong','direct']:
   out['pair'][tag]=tables([r[tag]for r in ok])
   if tag!='write':out['contrast'][tag]=paired(a,[r[tag]['success']for r in ok])
  h_adjust(out['contrast'])
  print('paired',len(ok),{k:(q['successful'],q['exact_calls'])for k,q in out['pair'].items()})
 groups={}
 for r in cells:
  if r['stage']=='order':groups.setdefault(r['index'],{})[tuple(r['requested'])]=r
 sets=[g for g in groups.values()if len(g)==12]
 if sets:
  assert all(len({(r['initial'],r['initial_image'])for r in g.values()})==1 for g in sets)
  order=out['order'];flat=[r for g in sets for r in g.values()]
  order['all']=tables(flat);order['prefix_mismatches']=0
  keys=list(sets[0])
  for g in sets:
   for j in range(4):
    same=[r for seq,r in g.items()if seq[0]==j]
    prefix={(r['decoded'][0],r['second_image'])for r in same}
    order['prefix_mismatches']+=int(len(prefix)>1)
  order['details']={str(p):tables([g[p]for g in sets])for p in keys}
  order['counts_by_seed']=[sum(q['success']for q in g.values())for g in sets]
  order['first']={str(j):tables([r for r in flat if r['requested'][0]==j])for j in range(4)}
  order['second']={str(j):tables([r for r in flat if r['requested'][1]==j])for j in range(4)}
  sim=lambda r,w:criterion(d[r['id']],w)
  ordered=np.array([[r['success']for r in [g[p]for p in keys]]for g in sets])
  matrix=np.array([[[sim(g[k],p)for p in keys]for k in keys]for g in sets])
  assert (matrix.sum(2)<=1).all()
  assert (ordered==np.diagonal(matrix,axis1=1,axis2=2)).all()
  order['confusion']=matrix.sum(0).tolist();order['labels']=[list(k)for k in keys]
  order['best_single']=int(matrix.sum((0,2)).max())
  order['best_per_seed']=int(matrix.sum(2).max(1).sum())
  order['uniform_expected']=float(matrix.sum()/12)
  rev=np.array([[sim(g[p[::-1]],p)for p in keys]for g in sets])
  order['reverse']=paired(ordered.ravel(),rev.ravel(),np.arange(len(sets)).repeat(12))
  order['both_orders']=sum(int(g[p]['success']and g[p[::-1]]['success'])for p in keys if p[0]<p[1]for g in sets)
  order['unordered_pairs']=len(sets)*6
  pairs=[(g[p],g[q])for g in sets for p in keys for q in keys if p[0]==q[0]and p[1]<q[1]]
  order['one_word_pairs']=len(pairs);order['one_word_both']=sum(int(l['success']and r['success'])for l,r in pairs)
  print('orders',order['all'],order['reverse']['base'],order['both_orders'],order['one_word_both'])
 if not preview:
  assert len(ok)==50 and len(sets)==10
  save(R/'basket_summary.json',out);save(R/'basket_rows.json',cells)
if __name__=='__main__':summarize('preview'in sys.argv)
