"""Verify paired counterfactual histories in the single-camera experiment.
No unobserved outcomes are plugged in. For every counterfactual readout,
either we have a matched successful/unsuccessful rollout, or the shared
prefix failed before reaching this decision (counts as a task failure)."""
from paired import *
from bridge_design import checkplan
import sys,csv
targets=['protected','raw','remote','direct','rotate','reverse','exposed','noalign','visual','intercept','natural_step']
def allowed():
 for r in checkplan():
  for s in r['tests']:
   for j in [0,1]:
    for z in ['protected','opposite']+(['remote']if s==r['tests'][0]else []):
     uid=f"switch_{r['key']}_{s}_{j}_{z}"
     yield (uid,dict(mode=z,seed=s,stress=j,**{k:r[k]for k in ['key','group','rank','case']}))
def exhaust(ignore=False):
 data=lines(R/'bridge_live.jsonl');ids={};wanted=dict(allowed());log=sha(P/'lock_bridge_run.json')
 assert len(wanted)==1632
 for r in data:
  key=r['id'];assert key not in ids and key in wanted and r['lock']==log,key
  assert all(r[k]==a for k,a in wanted[key].items())
  ids[key]=r
 if not ignore:assert len(ids)==len(wanted),[k for k in wanted if k not in ids][:5]
 return ids
def check(a,b,mode):
 # Held response, fixture, first images to both skills, initial state, decision-time RGB.
 n=min(len(a['trace']),2)
 assert len(b['trace'])>=n
 same=dict(init=a['sim']['initsha']==b['sim']['initsha'],renderer=a['sim']['renderer']==b['sim']['renderer'],
       history=all(z['frame']==t['frame']and z['choice']==t['choice']for z,t in zip(a['trace'][:n],b['trace'][:n])),
       decision=a['decision_frame']==b['decision_frame'],diag=a['sim']['diagnosis'][:1]==b['sim']['diagnosis'][:1],
       branch=(not a['gate']or mode!='opposite'or a['retry']!=b['retry']))
 assert all(same.values()),[a['id'],b['id'],same]
 assert bool(a['gate'])==bool(b['gate'])
 if a['gate']:
  assert all((u>0)==(b['gate'][m][k]>0)for m,f in a['gate'].items()for k,u in f.items()),(a['id'],b['id'])
def process(a,b,c):
 check(a,b,'opposite')
 if c:check(a,c,'remote')
 n=a['gate']is not None
 assert n==bool(a['sim']['diagnosis'])
 init=a['sim']['initsha']
 first=a['sim']['diagnosis'][0]if n else None
 scores={};arms={}
 for m in ['tri','C']:
  for k in targets:
   scores[(''if m=='tri'else'C_')+k]=float(a['gate'][m][k])if n else None
 if n:
  scores.update(never=1.,always=-1.,opposite=-1. if scores['protected']>0 else 1.,
     oracle=1. if first['held']else -1.,aperture=first['aperture']-.009)
  assert a['retry']==(scores['protected']<=0)
 else:
  scores.update(never=None,always=None,opposite=None,oracle=None,aperture=None)
  assert not a['sim']['ordered']and not b['sim']['ordered']
 for k,v in scores.items():
  retry=bool(n and v<=0);r=a if retry==a['retry']else b
  if k=='remote' and c:
   assert retry==c['retry']and all(c['sim'][f]==r['sim'][f]for f in ['steps','ordered','first','ever','stable','diagnosis']),[a['id'],c['id']]
  t=r['sim']
  arms[k]=dict(id=r['id'],retry=retry,success=t['ordered'],stable=t['stable'],ever=t['ever'],budget=t['ordered']and t['steps']<=520,steps=t['steps'])
 return dict(id=a['id'],key=a['key'],case=a['case'],group=a['group'],seed=a['seed'],rank=a['rank'],stress=a['stress'],
   init=init,rgb=a['decision_frame'],initial_rgb=a['trace'][0]['frame'],physical=first,
   held=first['held']if n else None,called=n,remote_verified=c is not None,scores=scores,arms=arms)
def gather(preview=False):
 ids=exhaust(preview);out=[]
 for id,r in allowed():
  if r['mode']!='protected'or id not in ids:continue
  a=ids[id];b=ids.get(id.replace('_protected','_opposite'));c=ids.get(id.replace('_protected','_remote'))
  if b is None:continue
  out.append(process(a,b,c))
 if not preview:
  assert len(out)==768 and sum(u['remote_verified']for u in out)==96
 return out,len(ids)

def crossing(delta,rows,tries=10000):
 # Ranks were sampled once per factor. Within a rank there are 8 draws,
 # shared across scenes, each with both levels of the actuator challenge.
 # Reweight both scene within factor AND seed within rank. Preserve all pairs.
 import numpy as np
 GG=sorted({r['group']for r in rows});NN=sorted({r['key']for r in rows});SS=sorted({r['seed']for r in rows})
 a=np.zeros((len(NN),len(SS)));n=np.zeros_like(a)
 for r,x in zip(rows,delta):
  i,j=NN.index(r['key']),SS.index(r['seed']);a[i,j]+=x;n[i,j]+=1
 blocks=[[j for j,k in enumerate(NN)if k.startswith(g+'_')]for g in GG]
 seeds=[[j for j,k in enumerate(SS)if (k-72100)//8==h]for h in range(6)]
 rng=np.random.default_rng(27182)
 def draw(blocks,width):
  z=np.zeros((tries,width))
  for b in blocks:
   if not b:continue
   z[:,b]=rng.multinomial(len(b),[1./len(b)]*len(b),tries)
  return z
 u=draw(blocks,len(NN));v=draw(seeds,len(SS))
 top=((u@a)*v).sum(1);bot=((u@n)*v).sum(1)
 return np.quantile(top[bot>0]/bot[bot>0],[.025,.975]).tolist()
def analysis(rows,full=False):
 a=dict(n=len(rows),environments=len({r['key']for r in rows}),initials=len({r['init']for r in rows}),seeds=len({r['seed']for r in rows}),
        no_decision=sum(not r['called']for r in rows),branches={},contrast={})
 if not rows:return a
 names=list(rows[0]['arms'])
 v=lambda k,f:np.asarray([r['arms'][k][f]for r in rows])
 ids=[r['key']for r in rows];seeds=[r['seed']for r in rows]
 main=v('protected','success');choice=v('protected','retry')
 h=[r for r in rows if r['called']]
 for k in names:
  nd=v(k,'success');f=v(k,'retry');steps=v(k,'steps')
  r=dict(success=int(nd.sum()),stable=int(v(k,'stable').sum()),ever=int(v(k,'ever').sum()),budget=int(v(k,'budget').sum()),
   retry=int(f.sum()),different=int(sum(f!=choice)),steps=float(steps.mean()),duration=[int(steps.min()),int(steps.max())])
  if h:
   r['decision']=cls([z['held']for z in h],[z['scores'][k]for z in h],[z['seed']for z in h],full and k in ('protected','raw','direct','C_protected','C_raw'))
  a['branches'][k]=r
  if k=='protected':continue
  delta=main.astype(float)-nd
  if full:
   z=paired(main,nd,ids);z.update(seed_ci=ci(delta,seeds),cross_ci=crossing(delta,rows));a['contrast'][k]=z
  else:a['contrast'][k]=dict(gain=float(delta.mean()),won=int(sum(delta>0)),lost=int(sum(delta<0)))
 if full:h_adjust({k:a['contrast'][k]for k in ['raw','remote','direct','noalign','always','never']})
 a['matched_random']=float(((1-choice.mean())*v('never','success')+choice.mean()*v('always','success')).mean())
 a['both']=int(sum(v('never','success')&v('always','success')))
 a['only_no']=int(sum(v('never','success')&~v('always','success')))
 a['only_retry']=int(sum(~v('never','success')&v('always','success')))
 a['upper']=int(sum(v('never','success')|v('always','success')))
 return a
def relative(rows,clean):
 paired=[(r,clean[r['seed'],r['stress']])for r in rows if (r['seed'],r['stress'])in clean and clean[r['seed'],r['stress']]['init']==r['init']]
 if not paired:return None
 out=dict(n=len(paired),identical_first=sum(a['initial_rgb']==b['initial_rgb']for a,b in paired))
 score=lambda z,k:int(z['arms'][k]['success'])
 for k in ('raw','direct','noalign','visual','C_raw'):
  a,b,c,d=np.array([[score(r,k),score(r,'protected'),score(o,k),score(o,'protected')]for r,o in paired]).T
  loss=(c==1)&(a==0);rescued=loss&(b==1)
  diff=(b-a)-(d-c)
  out[k]=dict(raw_clean=int(c.sum()),main_clean=int(d.sum()),raw=int(a.sum()),main=int(b.sum()),
   broken=int(loss.sum()),saved=int(rescued.sum()),lost=int(((a==1)&(b==0)).sum()),main_drop=float((d-b).mean()),did=float(diff.mean()),
   ci=ci(diff,[r['seed']for r,_ in paired]))
 return out

def summary(preview=False):
 rows,count=gather(preview)
 out=dict(recorded=count,paired=len(rows),remote_checks=sum(r['remote_verified']for r in rows),blocks={},contexts={})
 clean={(r['seed'],r['stress']):r for r in rows if r['group']=='clean'}
 for g in ['perturbed']+sorted({r['group']for r in rows}):
  group=[r for r in rows if (r['group']!='clean'if g=='perturbed'else r['group']==g)]
  if not group:continue
  d=out['blocks'][g]={}
  for key,opt in [('all',None),('normal',0),('stress',1)]:
   rr=[r for r in group if opt is None or r['stress']==opt]
   q=analysis(rr,not preview and g in ['perturbed','clean'])
   if g!='clean':q['matched']=relative(rr,clean)
   d[key]=q
   if opt is None or g in ['perturbed','clean']:
    print(g,key,len(rr),{k:v['success']for k,v in q['branches'].items()if k in ['protected','raw','remote','direct','exposed','noalign','visual','always','never','oracle','aperture','C_protected','C_raw']},'uncalled',q['no_decision'])
 if not preview:
  for g in sorted(set(r['key']for r in rows)):
   group=[r for r in rows if r['key']==g];out['contexts'][g]=analysis(group)
  save(R/'bridge_summary.json',out);save(R/'bridge_pairs.json',rows)
 return out
if __name__=='__main__':summary('preview'in sys.argv)

