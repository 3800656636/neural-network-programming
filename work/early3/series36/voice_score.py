from stats36 import *
from scipy.optimize import linear_sum_assignment
def summary(tag,rows,keys):
 write(f'summary/V_{tag}_fold.csv',rows)
 results=[];group={}
 for r in rows:group.setdefault(tuple(r[k]for k in keys),[]).append(r)
 for k,a in group.items():
  ans={**dict(zip(keys,k)),'rows':len(a)}
  for v in list(a[0]):
   if v not in [*keys,'fold','rep']:
    ans[v]=np.mean([w[v]for w in a])
  results.append(ans)
 write(f'summary/V_{tag}.csv',results)
def test():
 r=[];words=[];actions=[];evidence=[];preds={};group=[]
 tags=read('summary/V_probes.csv')
 tables=dict(np.load('data/voiceProgramTruth.npz'));g,t=tables['g'],tables['T']
 ok=Path('raw/voiceScores_5.npz').is_file()
 for i in range(6):
  truth=dict(np.load(f'data/voiceGrader_{i}.npz'))
  pred=dict(np.load(f'raw/voiceReaders_{i}.npz'))
  cluster=dict(np.load(f'raw/voiceTerms_{i}.npz'))
  pseudo=dict(np.load(f'raw/voicePseudo_{i}.npz'))
  for entry in tags:
   if int(entry['fold'])!=i:continue
   name=entry['name'];key=name+'_'+entry['rep']
   x=cluster[key];y=pseudo[key]
   q=np.bincount(x*10+truth['A'],minlength=(x.max()+1)*10).reshape(-1,10)
   a,b=linear_sum_assignment(-q)
   r.append(dict(fold=i,rep=entry['rep'],method=name,clusters=len(q),aligned=float(entry['aligned']),accuracy=(y==truth['A']).mean(),whole=float((y==truth['A']).all()),best=q[a,b].sum()/q.sum(),extra=int(entry['extra'])))
  ix=np.load(f'models/say_{i}.npz')['ix']
  for k in ('E','V'):
   z=0 if k=='E' else 1
   target=truth[k];idx=ix[z];n=np.arange(len(g))[:,None]
   def expected(y):return t[n,g[n,y[idx[:,0]]],y[idx[:,1]]]
   goal=expected(target)
   for role,v in pred.items():
    y=v[z].argmax(-1)
    words.append(dict(fold=i,split=k,method=role,read=(y==target).mean(),pair=(expected(y)==goal).mean()))
   if not ok:continue
   p=np.load(f'raw/voiceScores_{i}.npz');wt=np.load(f'raw/voiceWrite_{i}.npz')['weight'][z]
   base=p['original'+k];recon=p['reconstruction'+k]
   readout=pred['self_rbf'][z].argmax(-1)
   pair=expected(readout)
   both=(readout==target)[idx].all(1)
   choose=wt.argmax(-1)
   evidence.append(dict(fold=i,split=k,base=(base==target).mean(),recon=(recon==target).mean(),correctA=(readout==target).mean(),both=both.mean(),decision=(pair==goal).mean(),winner=(choose==goal).mean(),same=(choose==pair).mean()))
   model={'selfChoice':pair,'referenceChoice':expected(base),'plain':recon[idx[:,0]],'mixtureChoice':choose}
   for key in ('code','mean'):
    model['soft'+key]=p[key][z]
    model['hard'+key]=p['bank_'+key][pair]
    model['oracle'+key]=p['bank_'+key][goal]
    model['offByOne'+key]=p['bank_'+key][(pair+1)%10]
   for key,y in model.items():
    v=(y==goal)
    actions.append(dict(fold=i,split=k,method=key,hit=v.mean(),agree=(y==pair).mean(),conditional=v[both].mean(),all=v.all(1).mean(),min=v.mean(1).min(),max=v.mean(1).max()))
    preds.setdefault((k,key),[]).append(v.mean(1))
 summary('alignment',r,['method'])
 summary('read',words,['split','method'])
 if ok:
  summary('support',evidence,['split']);summary('write',actions,['split','method'])
  dif=[]
  for (k,key),v in preds.items():
   mat=np.stack(v)
   for reference in ('plain','selfChoice','hardcode'):
    if reference==key:continue
    delta=mat-np.stack(preds[k,reference])
    dif.append(dict(split=k,method=key,reference=reference,**interval(twoway(delta),'effect'),win=(delta.mean(1)>0).sum()))
  write('summary/V_contrasts.csv',dif)
if __name__=='__main__':test()
