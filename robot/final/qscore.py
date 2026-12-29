"""Merge only after the new cross-camera decision log is permanent."""
from paired import *
from score_w import diff
from circuit_score import matched
import csv,sys
def outcome():
 for name in ['q_images','q_method','q_trained','q_pred','q_blind']:
  for path,v in read(P/f'lock_{name}.json').items():assert sha(Path(path))==v
 from u_data import metadata,metadata_u
 _,(E,I,S,G,U,A)=metadata();_,(E1,I1,F1,S1,G1,A1)=metadata_u()
 obs=read(P/'qdata.json')['blind']
 labels=list(csv.DictReader((P/'q_blind.tsv').open(encoding='utf-8-sig'),delimiter='\t'))
 assert len(labels)==len(obs)==len(set(a['ep']for a in obs))==200
 y=np.asarray([a['held']=='1'for a in labels]);ok=np.asarray([a['held']!='?'for a in labels])
 rows=[];tgt=[]
 d={k:np.asarray(v)for k,v in read(R/'q_read.json').items()}
 for j,(q,r)in enumerate(zip(obs,labels)):
  assert q['num']==int(r['num'])==j and r['held']in ('?','1','0')
  t,p=[q['offset']+q['event'][k]for k in ('t','pre')]
  e,i,s,g,a=(E1,I1,S1,G1,A1)if q['ep']>=1214 else(E,I,S,G,A)
  assert e[t]==e[p]==e[t+4]==q['ep'] and i[t]==q['event']['t']
  r.update(episode=q['ep'],frame=q['event']['t'],subset=q['partition'],z=float(s[t,2]-s[p,2]),g=float(g[t]),up=float(s[t,2]-s[p,2]-.015),aperture=float(.945-g[t]))
  v=s[t+4]-s[p];v[3:]=np.arctan2(np.sin(v[3:]),np.cos(v[3:]))
  tgt.append(np.r_[v[:3]/.13,v[3:]/.55,(g[t+4]-.5)/.44])
  r.update({k:float(a[j])for k,a in d.items()if a.ndim==1})
  rows.append(r)
 with (R/'q_scores.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 y=y[ok];tgt=np.array(tgt);sel=lambda k:np.asarray([q[k]for q in rows])[ok]
 keys=['decision','rank','single','distributed','rule','height','gap','up','aperture','early','short','early_rank','short_rank','remote','swap']
 out=dict(n=200,judged=len(y),abstained=200-len(y),positive=int(y.sum()),negative=int((~y).sum()),choices=read(M/'q_choice.json'),classes={},effect={},contrast={})
 for k in keys:
  o=cls(y,sel(k),interval=True)
  out['classes'][k]=o
  if k in ['distributed','single','short','early','remote','swap']:out['contrast'][k]=diff(y,sel('decision'),sel(k))
  print(k,o['correct'],round(o['ba'],4),round(o['auc'],4),flush=True)
 assert np.array_equal(sel('rank')>0,sel('decision')>0)
 def err(z):
  p=d[z+'pose']
  return dict(vision=d[z+'visual'],pose=abs(tgt-p).mean(1),along=((p[:,2]-p[:,6])-(tgt[:,2]-tgt[:,6]))**2)
 orig=err('')
 for key in ('swap','remote','last'):
  t=err(key+'_');a={}
  for k,v in t.items():
   a[k]=dict(before=float(orig[k].mean()),after=float(v.mean()),delta=float((v-orig[k]).mean()),ci=ci(v-orig[k]))
  a.update(features=float(d[key+'_state'].mean()))
  if key!='last':
   flips=d['decision']!=d[key]
   a.update(flips=int(flips.sum()),visible=int(flips[ok].sum()),flip_reference=float(d['flip_ref'].mean()),relative_ci=ci(flips-d['flip_ref']))
  out['effect'][key]=a
 values={k:sel(k)for k in ('decision','rank','distributed','height','rule','up','aperture')}
 for name in ('lift','both'):out['match_'+name]=matched(y,sel('z'),sel('g'),values,name=='both')
 out['flip_effect']=paired(d['decision']!=d['swap'],d['decision']!=d['remote'])
 out['bounds_on_accuracy']=[out['classes']['decision']['correct']/200,(out['classes']['decision']['correct']+out['abstained'])/200]
 save(R/'q_summary.json',out)
 print(out['flip_effect'],out['classes']['decision'])
def simulation():
 a=read(R/'u_live_pairs.json');d=read(R/'q_sim.json')
 assert len(a)==160 and len(d)==sum(q['called']for q in a)
 result={};log=[]
 for q in a:
  v={};t=d.get(q['id'])
  if t is not None:
   for tag in ['decision','swap','remote','single','never','always','C','mapped']:
    f=t[tag]if tag in t else q['score']['raw'if tag=='single'else tag]
    path=q['paths']['always'if f<=0 else 'never']
    assert path['retry']==(f<=0)
    v[tag]=dict(score=f,success=bool(path['success']),steps=path['steps'],id=path['id'],retry=f<=0)
  log.append(dict(id=q['id'],called=q['called'],physical=q['held'],seed=q['seed'],group=q['group'],stress=q['stress'],scores=t,paths=v))
 for label,sample in [('all',log),('novel',[r for r in log if r['group']!='clean'])]:
  called=[q for q in sample if q['called']]
  x=lambda k:np.asarray([q['called']and q['paths'][k]['success']for q in sample],bool)
  a={};unit=[q['seed']for q in sample]
  for k in called[0]['paths']:
   y=[q['physical']for q in called]
   z=[q['paths'][k]['score']for q in called]
   w=[q['seed']for q in called]
   a[k]=dict(n=len(sample),cls=cls(y,z,w,True),success=int(x(k).sum()),paired=paired(x('decision'),x(k),unit))
   if k=='decision':a[k]['rank']=cls(y,[q['scores']['rank']for q in called],w,True)
  result[label]=a;print(label,{k:z['success']for k,z in a.items()})
 save(R/'q_pairs.json',log);save(R/'q_execution.json',result)
if __name__=='__main__':simulation()if 'sim'in sys.argv else outcome()

