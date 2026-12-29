from stats36 import *
def run():
 rows=[];changes=[]
 for mode in ['en1','zh1','en2','zh2']:
  file=Path(f'raw/H_q_{mode}.npz')
  if not file.exists():continue
  f=np.load(file)
  target=f['after'];prior=f['before']
  edit=target!=prior;protect=~edit;n=len(target)
  assert (edit.sum(1)==2).all() and (protect.sum(1)==4).all()
  orig=f['intact_scores'].argmax(2)
  full=f['rerender_scores'].argmax(2)
  well=(orig==prior).all(1)&(full==target).all(1)
  hard=(orig==prior)&edit&(full==target)
  w=boot_w(n,2500,751226);store={}
  for nm in f.files:
   if not nm.endswith('_scores'):continue
   key=nm[:-7]
   logits=f[nm];pred=logits.argmax(-1);normal=f[key+'_unconstrained']==f['digits'][target]
   good=pred==target
   harm=(orig==prior)&protect
   prob=np.exp(logits-logits.max(-1,keepdims=True))
   tprob=np.take_along_axis(prob/prob.sum(-1,keepdims=True),target[:,:,None],axis=2)[:,:,0]
   metrics=dict(all=good.all(1),allOpen=normal.all(1),micro=good.mean(1),microOpen=normal.mean(1),oldAll=(pred==prior).all(1),equalOriginal=(pred==orig).all(1),equalRerender=(pred==full).all(1),editBoth=(good|protect).all(1),edit=(good&edit).sum(1)/2,editOpen=(normal&edit).sum(1)/2,untouched=(good&protect).sum(1)/4,changed=(((pred!=orig)&protect)).sum(1)/4,retained=(((pred==prior)&edit)).sum(1)/2,newProbability=(tprob*edit).sum(1)/2)
   store[key]=metrics
   row=dict(mode=mode,method=key,prefix=n,bothReachable=well.sum(),allReachable=good[well].all(1).mean() if well.any() else '',writable=hard.sum(),editRepaired=good[hard].mean() if hard.any() else '',protectedCorrect=harm.sum(),protectedHarmed=(~good[harm]).mean() if harm.any()else '')
   for m,tt in zip(metrics,bootmat(np.stack(list(metrics.values()),axis=1),w).T):row.update(interval(tt,m))
   rows.append(row)
  assert np.array_equal(orig,f['reset_scores'].argmax(-1))
  for a,b in [('swapV','intact'),('swapV','wrongV'),('swapV','rerender'),('swapV','donorV'),('swapKV','swapV'),('donorKV','rerender'),('donorVspan','donorV')]:
   for what in ['all','edit','untouched','allOpen']:
    dt=store[a][what].astype('d')-store[b][what]
    v=np.percentile(w@dt/n,[2.5,97.5])
    changes.append(dict(mode=mode,A=a,B=b,metric=what,diff=dt.mean(),lo=v[0],hi=v[1]))
  print(mode,n,'eligible',well.sum(),'native',round(float(store['intact']['oldAll'].mean()),3),[(k,round(float(store[k]['all'].mean()),3),round(float(store[k]['edit'].mean()),3))for k in ['intact','rerender','swapV','swapK','swapKV','donorV','donorVspan']])
 write('summary/H_q.csv',rows);write('summary/H_q_pairs.csv',changes)
if __name__=='__main__':run()
