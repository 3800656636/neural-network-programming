"""How much did an environment move the same readout at the same simulated start?
Reference: the same model, same physical initialization in the clean branch. This is not an object pose.
"""
from board import *
def cue(r):
 if [t['choice']for t in r['trace']]!=expected[r['scene']]:return None
 t=next((t for t in r['trace']if 'aim'in t),None)
 if not t:return None
 return t['aim']['signals']
def norm(a):return float(np.linalg.norm(a)*1.e3)
def feature(x):
 return np.clip(np.asarray(x),-.026,.026)
def record(arms,clean):
 rows=[]
 for g in arms:
  z=g['main']
  if bare(z)not in ('supp','repeat','official'):continue
  if card(z)[0]in ('add','layout'):continue
  ref=clean[z['scene'],z['index']]
  if ref['sim']['initsha']!=z['sim']['initsha']:continue
  p=cue(z);d=cue(ref)
  scores={}
  if d and p:
   for name,k in [('raw','raw'),('edit','edited'),('teacher','teacher')]:
    scores[name]=norm(feature(p[k])-feature(d[k]))
    scores[name+'_vs_orig']=norm(feature(p[k])-feature(d['raw']))
   scores['target_error']=norm(feature(p['edited'])-feature(p['teacher']))
   scores['normal_target_error']=norm(feature(d['edited'])-feature(d['teacher']))
   scores['residual_mm']=[float(v*1000)for v in p['residual']]
   scores['size']=p['write_frac'][0]
   scores['changed_prediction']=p['changeP'][0]
  rows.append(dict(id=z['id'],group=card(z)[0],scene=z['scene'],case=z['case'],index=z['index'],init=z['sim']['initsha'],block=bare(z),
   same_image=z['trace'][0]['frame']==ref['trace'][0]['frame'],clean=ref['sim']['ordered'],success=z['sim']['ordered'],orig=g['raw']['sim']['ordered'],features=scores))
 return rows
def report(items):
 q=[r['features']for r in items if r['features']]
 out=dict(matched=len(items),called=len(q),same_image=sum(x['same_image']for x in items))
 if q:
  v={k:np.asarray([x[k]for x in q])for k in q[0]}
  out.update(median={k:np.median(a,axis=0).tolist()for k,a in v.items()},mean={k:a.mean(0).tolist()for k,a in v.items()},
   closer=int(sum(v['edit']<v['raw'])),teacher_sub_mm=int(sum(v['target_error']<1)),improved=int(sum(v['residual_mm'][:,3]<v['residual_mm'][:,0])),
   capped=int(sum(v['size']>.54999)),prediction_changed=int(sum(v['changed_prediction']>0)))
 return out
def run():
 full='preview'not in sys.argv
 v,cov=found('plus',full);blocks,_=paired_sets(v)
 arms=[g for g in blocks if 'main'in g and len(g)==(2 if bare(g['main'])=='repeat'else 5)]
 clean={(v['main']['scene'],v['main']['index']):v['main'] for v in arms if bare(v['main'])=='clean'}
 items=record(arms,clean)
 out={}
 for block in ('official','repeat','supp'):
  b=[x for x in items if x['block']==block]
  if not b:continue
  out[block]={}
  for task in ['all','pot','k4']:
   c=[x for x in b if task=='all'or x['scene']==task]
   out[block][task]={'total':report(c)}
   for name in sorted(set(x['group']for x in c)):out[block][task][name]=report([x for x in c if x['group']==name])
  t=out[block]['all']['total']
  print(block,t['matched'],t['called'],t['teacher_sub_mm'],t['closer'],t['median']['raw'],t['median']['edit'],t['median']['residual_mm'])
 if full:save(R/'position_drift.json',out);save(R/'position_pairs.json',items)
if __name__=='__main__':run()
