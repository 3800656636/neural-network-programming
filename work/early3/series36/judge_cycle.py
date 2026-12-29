from judge_relate import *
from scipy.cluster.hierarchy import fcluster,linkage
def reject_result():
 rows=[]
 for s in seeds:
  y=labels(s)[1]
  d=np.load(f'raw/reject_{s}.npz')
  for v,guess in zip(d['report'],d['chosen']):
   i,j,l,prob,null,maxp,logodds=v
   g=list(cases())[int(i)]
   rows.append(dict(seed=s,group=g,world=int(j),transitions=int(l),all=(guess==y).all(),word=(guess==y).mean(),accept=prob>.95,falseAccept=(prob>.95) and (guess!=y).any(),ignoreNull=(maxp>.95),prob=prob,probNoMatch=null,logodds=logodds))
 dump('summary/C5_null_world.csv',rows)
 sm=agg(rows,['group','transitions'],['all','word','accept','falseAccept','ignoreNull','prob','probNoMatch'])
 dump('summary/C5_null.csv',sm)
 for r in sm:
  if r['transitions']==512:print(r['group'],np.round([r[k] for k in ['all','accept','falseAccept','ignoreNull']],4))
def cycle_result():
 logs=[];panel=[]
 for s in seeds:
  cn,y,p=labels(s);f=np.load(f'raw/motif_{s}.npz')
  c=np.unique([w[-1]for w in cn],return_inverse=True)[1]
  g=fcluster(linkage(f['effect'],method='complete',metric='cosine'),.05,'distance')-1
  z=np.array([g[y[c==u][0]]for u in range(4)])
  assert (g[y]==z[c]).all()
  for name in Path('raw').glob(f'cycle_{s}_*.csv'):
   data=list(csv.DictReader(name.open(encoding='utf-8-sig')))
   for row in data:
    ref=z if row['stage']=='word'else y
    row['word']=float(np.mean(np.fromstring(row['after'],sep=' ')==ref))
    row['beforeWord']=float(np.mean(np.fromstring(row['before'],sep=' ')==ref))
    row['whole']=int(row['word']==1.)
    row['beforeWhole']=int(row['beforeWord']==1.)
    row['falseStable']=int(row['changed']=='0' and row['word']<1)
    logs.append(row)
   for k in ['word','hybrid']:
    for count in sorted(set(int(a['transitions'])for a in data if a['stage']==k)):
     subset=[r for r in data if r['stage']==k and int(r['transitions'])==count]
     first,last=subset[0],subset[-1]
     panel.append(dict(seed=s,setting=last['setting'],variant=last['variant'],stage=k,n=count,word=last['word'],exact=last['whole'],before=first['beforeWord'],agreement=last['agreement'],rec=last['rec'],rounds=len(subset),misses=int(last['changed']),anchors=last['anchors'],collapse=last['collapse'],confidence=last['confidence'],falseStable=last['falseStable']))
 dump('summary/C5_steps.csv',logs);dump('summary/C5_panel.csv',panel)
 sm=agg(panel,['setting','variant','stage','n'],['word','exact','before','agreement','rec','rounds','misses','anchors','collapse','confidence','falseStable'])
 dump('summary/C5.csv',sm)
 for r in sm:
  if r['n']in (32,6144) or r['setting']=='shared' and r['variant']=='main':
   print(*[r[k] for k in ['setting','variant','stage','n']],np.round([r[k] for k in ['word','exact','agreement','anchors','confidence','misses']],3))
if __name__=='__main__':
 if Path('raw/reject_6108.npz').exists():reject_result()
 if Path('raw/cycle_6108_shared_anonymousOnly.npz').exists():cycle_result()
