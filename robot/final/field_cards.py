from bridge_design import *
def cards():
 old={x['case']for x in checkplan()};ls=read(P/'plus.json')+read(P/'supplement.json')
 rr=random.Random(95921);a=[]
 for i,g in enumerate(['clean','view','add','light','layout','appearance','background','multi']):
  cand=sorted(r['id']for r in ls if r['id']not in old and r['group']==g and r['task']=='pot')
  k=0 if g=='clean'else rr.choice(cand)
  a.append(dict(key=f'real_{g}',case=k,group=g,tests=list(range(85500+8*i,85508+8*i))))
 f=P/'field_plan.json';v=dict(cards=a,fit=list(range(84900,84916)))
 if not f.exists():save(f,v)
 else:assert read(f)==v
 return a
def runs():
 for x in cards():
  for i in x['tests']:
   for z in [0,1]:
    for mode in ['protected','opposite']+(['raw','remote']if i==x['tests'][0]else []):
     yield dict(id=f"testW_{x['key']}_{i}_{z}_{mode}",key=x['key'],case=x['case'],group=x['group'],seed=i,stress=z,mode=mode)
if __name__=='__main__':
 a=cards();jobs=list(runs());print([(q['group'],q['case'])for q in a],len(jobs))
 assert len(jobs)==288

