from paired import *
def projection(x,select):
 x=np.asarray(x).reshape(-1,2,3).sum(1)[select]
 t=x.sum(0)
 if not len(x)or t[1]<1.e-12:return {}
 idx=np.random.default_rng(98752).integers(len(x),size=(8000,len(x)))
 v=x[idx].sum(1);q=v[:,0]/np.maximum(1.e-12,v[:,1])
 return dict(dot_ratio=float(t[0]/t[1]),interval=np.quantile(q,[.025,.975]).tolist(),rms_ratio=float(np.sqrt(t[2]/t[1])))
def extra(base,score,truth,twin):
 now=score<.5;old=base<.5
 flip=now!=old
 diff=truth!=truth[twin];same=~diff
 # Fit only a common offset on the unmodified gate. Diagnostic, never used for a policy.
 choices=np.r_[np.unique(base),1.0001]
 miss=((base[None,:]<choices[:,None])!=now[None,:]).sum(1)
 ans=dict(flips=int(flip.sum()),accuracy=int(sum(now==truth)),threshold_only_errors=int(miss.min()),threshold=float(choices[miss.argmin()]),
          auc=auc(truth,-score),changed_same=int(flip[same].sum()),changed_different=int(flip[diff].sum()),to_donor=int(sum((now==truth[twin])&diff)),
          paired_both=int(sum((diff&flip).reshape(-1,2).all(1))),paired_both_correct=int(sum((diff&flip&(now==truth[twin])).reshape(-1,2).all(1))))
 for y,name in [(1,'from_held'),(0,'from_empty')]:
  valid=diff&(truth==y);ok=valid&(old==truth)
  d=(score-base)*(1 if y else -1)
  ans[name]=dict(n=int(valid.sum()),eligible=int(ok.sum()),flips=int(flip[valid].sum()),
   correctly_turned=int(flip[ok].sum()),direction=int(sum(d[valid]>0)),delta=float(d[valid].mean()),delta_ci=ci(d[valid]))
 return ans
def run():
 pred=read(R/'swaps.json');res={}
 for k in ['verification','program']:
  d=pred[k];base=np.asarray(d['base']);twin=np.arange(len(base))^1
  if k=='verification':
   ref=read(R/'confirm_cup.json');assert ref['ids']==d['ids']
   y=np.array(ref['labels'],dtype=bool)
   lookup=None
  else:
   ref=read(R/'loop_pairs.json');assert [v['id']for v in ref]==d['ids']
   assert np.max(np.abs(base-[q['first_gate']for q in ref]))<.0002
   y=np.array([v['first_held']for v in ref])
   lookup=lambda gate:np.array([r['path']['never'if f<.5 else'always']['success']for f,r in zip(gate,ref)])
  diff=(y!=y[twin])[::2]
  ids=np.arange(len(y))//2
  out=dict(n=len(y),discordant_starts=int(diff.sum()),same_starts=int((~diff).sum()),arms={},before=cls(y,.5-base,ids))
  for tag,a in d['arms'].items():
   g=np.asarray(a['gate'])
   z=extra(base,g,y,twin)
   z.update(visual=float(np.mean(a['visual'])),mean_norm=float(np.mean(a['norm'])),change=float(np.mean(a['change'])))
   if a['error']:
    z.update(error=float(np.mean(a['error'])),error_ci=ci(a['error'],ids),local=projection(a['local'],diff),global_projection=projection(a['path'],diff))
   if lookup:
    z.update(rollout=paired(lookup(base),lookup(g),ids))
   out['arms'][tag]=z
   print(k,tag,z['from_held']['correctly_turned'],z['from_empty']['correctly_turned'],z['paired_both_correct'],z['threshold_only_errors'],z.get('rollout',{}).get('base'),flush=True)
  res[k]=out
 save(R/'swap_summary.json',res)
if __name__=='__main__':run()
