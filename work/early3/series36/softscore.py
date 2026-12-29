from stats36 import *
def score(s):
 out=Path(f'raw/soft_reply_{s}.npz')
 if not out.exists():return None
 h=np.load(f'data/soft_vault_{s}.npz');r=np.load(out)
 assert len(r.files)==25
 codes=h['answer'];v=h['vectors'];a=h['keyA'];b=h['keyB'];idx=h['restore']
 prior=np.load(f'data/private_vault_{s}.npz')['law']
 assert not (set(map(tuple,prior.reshape(-1,8)))&set(map(tuple,h['law'].reshape(-1,8))))
 ids=np.load(f'data/soft_access_{s}.npz')['programID']
 x=np.load(f'data/soft_camera_{s}.npz')['clip'];mem=np.load(f'models/soft_state_{s}.npz')['p']
 def unique(q):
  z=q[idx].reshape(-1,8,*q.shape[1:]);return np.all(z==z[:,:1])
 assert unique(x[:,0]) and unique(x[:,:,1]) and unique(mem[:,0])
 assert (np.sort(codes[idx].reshape(-1,8),axis=1)==np.arange(8)).all()
 other=np.linalg.norm(r['other']-v[b],axis=-1)
 values={}
 for k,y in r.items():
  if k=='other':continue
  ver,op=k.split('__')
  e=np.linalg.norm(y-v[codes],axis=1)[idx].reshape(256,64)
  d=np.linalg.norm(y-r[ver+'__base'],axis=1)[idx].reshape(256,64)
  correct=(e<=.1)
  m=dict(whole=correct.all(1),item=correct.mean(1),strict=(e<=.05).all(1),loose=(e<=.20).all(1),error=e.mean(1),readB=(other[idx].reshape(256,64)<=.1).mean(1),change=d.mean(1),maxDelta=d.max(1),maximum=e.max(1))
  values[k]=m
 return values
def run():
 records=[];data={}
 for s in range(6101,6109):
  val=score(s)
  if val is None:break
  for k,m in val.items():
   records.append(dict(seed=s,key=k,**{h:t.mean()for h,t in m.items()},worstChange=m['maxDelta'].max(),worstError=m['maximum'].max()))
   for h,t in m.items():data.setdefault((k,h),[]).append(t)
 assert data
 write('summary/soft_seed.csv',records)
 rows=[]
 for k in val if val else [a for a,b in data if b=='item']:
  row=dict(key=k)
  for (method,m),ar in data.items():
   if method!=k:continue
   z=np.array(ar,float)
   row[m]=z.mean()
   if m in ('whole','item'):
    row.update(interval(twoway(z,1600),m));row[m+'_min']=z.mean(1).min()
   if m in ('maxDelta','maximum'):row[m+'_worst']=z.max()
   row['models']=len(z)
  rows.append(row)
 write('summary/soft.csv',rows)
 np.savez_compressed('raw/soft_metrics.npz',**{k+'__'+m:np.array(v)for (k,m),v in data.items()})
 print('n',rows[0]['models'],len(rows))
 for r in rows:print(r['key'],round(r['item'],4),round(r['whole'],4),round(r['error'],5),flush=True)
if __name__=='__main__':run()
