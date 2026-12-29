from learn import *
def loadcsv(f):return list(csv.DictReader(open(f+'.csv',encoding='utf-8-sig')))
@torch.inference_mode()
def hard(n,x,Q):
 net=netof(n);a=np.load(n+'.npz');c=T(a['c']);h,ms,v=trace(net,x)
 ref=d2(v[:,3],c).argmin(-1)
 def freq(i):return F.one_hot(i,len(c)).float().mean(1)
 out=[]
 for p in Q:
  m=ms[:,0].reshape(-1,2,2,net.d)
  for u in p:
   m,_=net.step(h,m)
   if u>=0:m.flatten(1,2)[:,a['slot'][u]]=c[u]
  m,g=net.step(h,m)
  out.append(ar(freq(d2(g.flatten(1,2),c).argmin(-1))-freq(ref)))
 return np.array(out)
def check():
 R=[];comb=[];library={}
 for n in names:
  P,Y,A,pool,test,K,units,s,Z,add,pair,x=data(n)
  truth=np.load(n+'_truth.npz');ix=truth['idx'];V=truth['v']
  fs=np.load(n+'_forecast.npz')
  T3=fs['T3'];lookup={tuple(P[i]):j for j,i in enumerate(ix)}
  a=np.load(n+'.npz');Q=[];library[n]=[]
  for j,u in enumerate(units):
   ids=np.flatnonzero((P[test]!=u).all(1));q=P[test[ids[T3[ids,u].argmax()]]];Q.append(q)
  hardgain=hard(n,D['main'],Q)
  mean=act(n,D['main'],Q,detail=True)
  for j,(u,q) in enumerate(zip(units,Q)):
   i=lookup[tuple(q)];y=V[i,u]
   assert abs(y-mean[j,:,u].mean())<2e-6
   other=[lookup[tuple(np.where(np.arange(3)==j,-1,q))]for j in range(3)]
   rev=lookup[tuple(q[::-1])]
   perm=[lookup[o]for o in itertools.permutations(q)]
   h=hardgain[j,:,u]
   ids=np.where((P[A]!=u).all(1)&((P[A]>=0).sum(1)==2))[0]
   R.append(dict(net=n,unit=u,program='/'.join(map(str,q)),soft=100*y,hard=100*h.mean(),inc=(h>0).mean(),dec=(h<0).mean(),tied=(h==0).mean(),best_ablation=100*max(V[other,u]),reverse=100*V[rev,u],perm_avg=100*V[perm,u].mean(),best_any_pair=100*V[ids,u].max(),distinct_slots=len(set(a['slot'][q]))))
  # Natural co-activation targets, selected from development only, disjoint within each model
  f=ranks(a['dev_freq']);mat=f.T@f;used=set()
  for u,w in sorted(itertools.combinations(units,2),key=lambda t:-mat[t]):
   if u in used or w in used or mat[u,w]<=0:continue
   used.update([u,w])
   ids=np.where((P[test]!=u).all(1)&(P[test]!=w).all(1))[0]
   if not len(ids):continue
   valid=A[(P[A]!=u).all(1)&(P[A]!=w).all(1)]
   def value(y):return np.minimum(y[:,u],y[:,w])
   joint=value(V[len(A)+ids]);b=ids[np.argmax(value(T3[ids]))]
   program=P[test[b]];candidates={}
   for length in [1,2]:
    ok=valid[(P[valid]>=0).sum(1)==length]
    candidates[length]=ok[value(Y[ok]).argmax()]
   pc=ids[np.argmax(value(fs['pairs'][ids]))]
   comb.append(dict(net=n,unit=u,also=w,dev_corr=mat[u,w],program='/'.join(map(str,program)),random=100*joint.mean(),single=100*value(V)[candidates[1]],double=100*value(V)[candidates[2]],T3=100*value(V)[len(A)+b],pair_formula=100*value(V)[len(A)+pc],maximum=100*joint.max()))
   library[n].append(dict(target=[int(u),int(w)],sequence=program.tolist()))
  if library[n]:
   codes=[r['sequence']for r in library[n]]
   for tag in ['val','main','extra']:
    details=act(n,D[tag],codes,detail=True)
    for j,row in enumerate(comb[-len(codes):]):
     a1=details[j,:,row['unit']];a2=details[j,:,row['also']]
     row[tag+'_first']=a1.mean()*100;row[tag+'_second']=a2.mean()*100;row[tag+'_both']=((a1>0)&(a2>0)).mean()
 save('controls',R);save('compound',comb);Path('higher.json').write_text(json.dumps(library,indent=2))
 for k in list(R[0])[3:]:print(k,round(np.mean([r[k]for r in R]),5),sum(r[k]>0 for r in R),sum(r['soft']>r[k]+1e-5 for r in R))
 print('combo',len(comb))
 for k in list(comb[0])[5:]:print(k,round(np.mean([r[k]for r in comb]),5),sum(r[k]>0 for r in comb))
if __name__=='__main__':check()
