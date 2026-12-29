from stats36 import *
def run(tag):
 rows=[];curves=[];pool={}
 for f in Path('raw',tag).glob('*.json'):
  d=json.loads(f.read_text(encoding="utf8"))
  row=d.get('stats',d);rows.append(row)
  key=(row.get('breadth',1),row['size'],row['mode'])
  point=dict(breadth=key[0],size=key[1],mode=key[2])
  if 'curve'in d:
   for c in d['curve']:curves.append({**point,'seed':row['seed'],**c})
  panel=np.load(f.with_suffix('.npz'))
  arr=[]
  for item in ['in','out']:
   x=panel[item];assert x.shape==(32,4096)and np.isfinite(x).all()
   v=[x[:j].max(0)<=.1 for j in [1,16,32]]
   for z,j in zip(v,[1,16,32]):assert abs(z.mean()-row[item+str(j)])<1.e-6
   arr.extend(v)
   if tag=='rankG'and key[-1]=='fixed':assert (x[0]>=panel[item+'_lower']-1.e-5).all()
  pool.setdefault(key,{})[row['seed']]=np.array(arr,dtype=np.int8)
 if not rows:return
 write('summary/'+tag+'_seed.csv',rows)
 if curves:write('summary/'+tag+'_curves.csv',curves)
 table=[];pairs=[]
 for key in sorted(pool):
  group=[v for v in rows if (v.get('breadth',1),v['size'],v['mode'])==key]
  point=dict(breadth=key[0],size=key[1],mode=key[2])
  table.append({**point,'n':len(group),**{k:np.mean([v[k]for v in group])for k in group[0]if k not in [*point,'seed']},'worst16':min(v['in16']for v in group),'worst32':min(v['in32']for v in group)})
  if len(group)!=3 or key[-1]not in ('auto','basis'):continue
  for x in ['fixed','plain','gated']:
   other=(*key[:2],x)
   if pool[key].keys()!=pool.get(other,{}).keys():continue
   d=np.array([pool[key][s]-pool[other][s]for s in sorted(pool[key])])
   # Compress identical paired columns exactly within one test distribution.
   for i,metric in enumerate(['in1','in16','in32','out1','out16','out32']):
    a,ct=np.unique(d[:,i].T,axis=0,return_counts=True)
    r=np.random.default_rng(817243)
    t=r.multinomial(4096,ct/4096,5000)@a/4096
    j=r.multinomial(3,[1/3]*3,5000)/3
    z=(t*j).sum(1)
    pairs.append({**point,'vs':x,'metric':metric,'difference':d[:,i].mean(),'lo':np.quantile(z,.025),'hi':np.quantile(z,.975),'seedsWon':int((d[:,i].mean(1)>0).sum())})
 if pairs:write('summary/'+tag+'_pairs.csv',pairs)
 write('summary/'+tag+'.csv',table)
 print(tag,len(rows))
 for d in table:
  print(*(d[x]for x in ['breadth','size','mode','n']),*(round(d.get(x,0),4)for x in ['in1','in16','in32','out16','inPlaneCeiling','rank','seconds']))
if __name__=='__main__':run('rankG');run('longG')
