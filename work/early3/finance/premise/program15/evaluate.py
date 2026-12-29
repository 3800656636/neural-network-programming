from learn import *
def run():
 rows=[];scores=[];cases=[];macros={}
 for n in names:
  P,Y,A,pool,test,K,units,s,Z,add,pair,x=data(n)
  fc=np.load(n+'_forecast.npz')
  pred={k:fc[k]for k in fc.files if k!='record'}
  # checked only after predictions have been frozen
  ix=np.r_[A,test];q=Path(n+'_truth.npz')
  np.savez_compressed(q,idx=ix,v=act(n,D['main'],P[ix]))
  t=np.load(q);assert np.array_equal(t['idx'],ix)
  real=t['v'];truth=real[len(A):]
  methods=['random','single','double']+list(pred)+['oracle']
  macros[n]={}
  for u in units:
   ok=np.flatnonzero((P[test]!=u).all(1))
   y=truth[ok,u];avg=y.mean();best=y.max()
   for method in methods:
    select=None
    if method=='random':
     realized=avg
    elif method in ['single','double']:
     I=A[((P[A]>=0).sum(1)==(1 if method=='single'else 2))&(P[A]!=u).all(1)]
     select=I[Y[I,u].argmax()];realized=real[select,u]
    else:
     score=y if method=='oracle' else pred[method][ok,u]
     bestidx=ok[score.argmax()];select=test[bestidx];realized=truth[bestidx,u]
     if method!='oracle':
      scores.append(dict(net=n,unit=u,method=method,rank=float(ranks(y[:,None])[:,0]@ranks(score[:,None])[:,0]),mae=float(abs(y-score).mean()*100)))
    if method=='T3':macros[n][str(u)]=P[select].tolist()
    rows.append(dict(net=n,unit=u,method=method,program=''if select is None else '/'.join(map(str,P[select])),gain_pp=100*realized,above_random_pct=100*(realized-avg)/max(best-avg,1e-9),rank_percentile=100*((realized>y).sum()+.5*(realized==y).sum())/len(y)))
  print(n,len(test),flush=True)
  sel=np.array(list(macros[n].values()))
  h=act(n,D['main'],sel,detail=True)
  v=act(n,D['val'],sel,detail=True)
  for j,u in enumerate(units):
   g=h[j,:,u]
   cases.append(dict(net=n,unit=u,program='/'.join(map(str,sel[j])),val_pp=100*v[j,:,u].mean(),main_pp=100*g.mean(),pos=(g>0).mean(),loc_bp=h[j,:,-2].mean(),scale_bp=h[j,:,-1].mean()))
 save('search',rows);save('predictions',scores);save('cases',cases)
 Path('macros.json').write_text(json.dumps(macros,indent=2))
 for m in methods:
  R=[r for r in rows if r['method']==m];S=[r for r in scores if r['method']==m]
  print(m,*[round(np.mean([r[k]for r in R]),4)for k in ['gain_pp','above_random_pct','rank_percentile']],*[round(np.mean([s[k]for s in S]),4)for k in ['rank','mae'] if S])
if __name__=='__main__':run()

