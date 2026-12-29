"""Causal audit of a human-named direction, without fitting a downstream classifier."""
from paired import *
import csv,sys
from score_w import diff
def merged():
 from u_data import metadata,metadata_u
 rows=[];d=read(R/'circuit_real.json')
 for name,src,file in [('d2','independent','blind_review'),('w','wrist','wrist_blind'),('u','u_split','u_blind')]:
  conf=read(P/(src+'.json'))
  samples=conf if name=='d2'else conf['blind']
  grade=list(csv.DictReader((P/f'{file}.tsv').open(encoding='utf-8-sig'),delimiter='\t'))
  if name=='u':
   _,(E,I,F,S,G,A)=metadata_u();c=read(R/'u_holdout.json')['c']
  else:
   _,(E,I,S,G,U,A)=metadata()
   c=(read(R/'prospective_hand.json')if name=='d2'else read(R/'wrist_test_output.json')['legacy'])['scores']['local_gate']
  for i,(ob,gr)in enumerate(zip(samples,grade)):
   assert i==int(gr['num'])==ob['num']
   ev=ob.get('event',ob)
   t=ob['offset']+ev['t'];p=ob['offset']+ev['pre']
   u=ob['offset']+min(ev['n']-1,ev['t']+4)
   assert E[t]==E[p]==E[u]==ob['ep'] and I[t]==ev['t'] and I[p]==ev['pre']
   h=S[t,2]-S[p,2];g=G[t]
   row=dict(split=name,ep=ob['ep'],num=i,t=ev['t'],held=gr['held'],C=c[i],z=h,openness=g,up=h-.015,aperture=.945-g,blocked=A[t]-g-.04)
   row.update({k:q[i]for k,q in d[name].items()if not k.endswith('pose')})
   u6=S[u]-S[p];u6[3:]=np.arctan2(np.sin(u6[3:]),np.cos(u6[3:]))
   truth=np.r_[u6[:3]/.13,u6[3:]/.55,(G[u]-.5)/.44]
   for tag in ['next','swap','ortho','same','neutral']:
    a=d[name][tag+'_pose'][i];delta=abs(a-truth)
    row[tag+'_mae']=delta.mean()
    row[tag+'_target_mae']=delta[[2,6]].mean()
    row[tag+'_along_error']=abs((a[2]-a[6])-(truth[2]-truth[6]))
   assert abs(row['rule']-min(row['height'],row['gap']))<1.e-5
   rows.append(row)
 assert len(rows)==len({r['ep']for r in rows})==600
 assert not set(r['ep']for r in read(P/'wrist.json')['episodes']).intersection(r['ep']for r in rows)
 return rows
def matched(y,z,g,q,gripper=False):
 v=z[y,None]-z[~y]
 mask=abs(v)<=.010
 if gripper:mask&=abs(g[y,None]-g[~y])<=.05
 n=len(mask);m=mask.shape[1]
 if not mask.any():return dict(pairs=0)
 a=mask.any(1);b=mask.any(0)
 rng=np.random.default_rng(146)
 # Two independent trajectory resamples across cases and controls; a reused example has a shared multiplicity.
 J,K=np.where(mask)
 left=rng.multinomial(n,[1/n]*n,size=4000)
 right=rng.multinomial(m,[1/m]*m,size=4000)
 dist={};numer={};den=np.zeros(4000)
 for j in range(0,len(J),240):
  a0=slice(j,j+240);sel=left[:,J[a0]]*right[:,K[a0]]
  den+=sel.sum(1)
  for key,u in q.items():
   if key not in dist:
    v=u[y][J]-u[~y][K]
    dist[key]=(v>0)+.5*(v==0)
    numer[key]=np.zeros(4000)
   numer[key]+=sel@dist[key][a0]
 res={k:dict(value=float(t.mean()),ci=np.quantile(numer[k][den>0]/den[den>0],[.025,.975]).tolist())for k,t in dist.items()}
 return dict(pairs=len(J),positive=int(a.sum()),negative=int(b.sum()),auc=res)
def evaluate(rows,full):
 x=lambda k:np.asarray([r[k]for r in rows])
 ok=x('held')!='?';y=x('held')[ok]=='1'
 sel=lambda k:x(k)[ok]
 ks=['distributed','single','rule','height','gap','C','early','short','up','aperture','blocked','swap','same','ortho','neutral']
 out=dict(total=len(rows),judged=int(ok.sum()),classes={},intervention={},diff={},subgroup={})
 base=sel('distributed')
 for k in ks:
  out['classes'][k]=cls(y,sel(k),interval=full or k in ['distributed','rule'])
  if full and k in ('height','single','rule','C','early','short','up','swap','ortho'):
   out['diff'][k]=diff(y,base,sel(k))
 for tag in ['swap','ortho','same','neutral']:
  changes=(x('distributed')>0)!=(x(tag)>0)
  a=dict(flip=int(changes.sum()),visible=int(changes[ok].sum()),abschange=float(abs(x(tag)-x('distributed')).mean()),visual_effect=float(x(tag+'_effect').mean()))
  for k in ['mae','target_mae','along_error','vision']:
   d=x(tag+'_'+k)-x('next_'+k if k!='vision'else 'vision')
   a[k]=dict(delta=float(d.mean()),interval=ci(d))
  out['intervention'][tag]=a
 if full:
  scores={k:sel(k)for k in ('distributed','height','gap','rule','single','up','aperture','C')}
  for tag,idx in [('lifting',sel('up')>0),('other',sel('up')<=0)]:
   out['subgroup'][tag]={k:cls(y[idx],v[idx],interval=True)for k,v in scores.items()}
  for t in ['lift','both']:out['match_'+t]=matched(y,sel('z'),sel('openness'),scores,t=='both')
 print('n',len(rows),len(y),{k:round(out['classes'][k]['auc'],3)for k in ks},flush=True)
 return out
def run():
 for k,v in read(P/'lock_circuit_pred.json').items():assert sha(Path(k))==v
 rows=merged()
 with (R/'circuit_real.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 out={k:evaluate([q for q in rows if q['split']==k],False)for k in ['d2','w','u']}
 out['holdout']=evaluate(rows[:400],True);out['all']=evaluate(rows,True)
 save(R/'circuit_summary.json',out)
def simul():
 r=read(R/'u_live_pairs.json')
 pred=read(R/'circuit_sim.json')['records']
 assert len(r)==160 and len(pred)==sum(row['called']for row in r)
 out={};rows=[]
 for q in r:
  v=pred[q['id']]if q['called']else {}
  plans={}
  if v:
   for a,t in v.items():
    if '_effect'in a or a=='four':continue
    b=q['paths']['always'if t<=0 else 'never']
    assert b['retry']==(t<=0)
    plans[a]=dict(score=t,success=b['success'],retry=b['retry'],id=b['id'],steps=b['steps'])
  rows.append(dict(id=q['id'],plans=plans,held=q['held'],called=q['called'],group=q['group'],seed=q['seed'],stress=q['stress']))
 for k,a in [('all',rows),('novel',[q for q in rows if q['group']!='clean'])]:
  u=[q for q in a if q['called']];names=list(u[0]['plans'])
  arr=lambda t:np.array([q['called']and q['plans'][t]['success']for q in a],bool)
  seed=[q['seed']for q in a]
  out[k]={t:dict(success=int(arr(t).sum()),n=len(a),when=cls([q['held']for q in u],[q['plans'][t]['score']for q in u],[q['seed']for q in u],True),
       against_write=paired(arr('write'),arr(t),seed),against_raw=paired(arr('distributed'),arr(t),seed)) for t in names}
  print(k,{t:out[k][t]['success']for t in names})
 save(R/'circuit_pairs.json',rows);save(R/'circuit_outcome.json',out)
if __name__=='__main__':simul()if 'sim'in sys.argv else run()

