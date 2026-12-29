from stats36 import *
def check(s):
 h=np.load(f'data/private_vault_{s}.npz')
 ex=np.load(f'data/private_camera_{s}.npz')['clip'].astype(float)
 v=h['vectors'];n=len(h['law']);ix=h['restore'];ids=np.load(f'data/private_access_{s}.npz')['programID']
 assert np.array_equal(ids[ix],np.repeat(np.arange(n),64))
 z=np.load(f'raw/private_reply_{s}.npz')
 table=np.load(f'models/private_codes_{s}.npz')
 native=z['native'];other=z['other']
 assert np.array_equal(z['undo'],native)
 def equal(x):
  a=x[ix].reshape(-1,8,*x.shape[1:]);return bool(np.all(a==a[:,:1]))
 # All exposed records are bitwise identical within each group of eight.
 assert equal(ex[:,0]) and equal(ex[:,:,1]) and equal(native)
 assert np.min(np.linalg.norm(v[:,None]-v[None,:],axis=-1)+1e5*np.eye(8))>.2
 truth=h['answer']
 assert (np.sort(truth[ix].reshape(-1,8),1)==np.arange(8)[None]).all()
 a=h['keyA'];b=h['keyB']
 # Upper bound with both private histories made public. No command labels needed for the table.
 vel=ex[:,:,1]-ex[:,:,0]
 raw=table['raw'];ka,kb=np.linalg.norm(vel[:,:,None]-raw[None,None],axis=-1).argmin(-1).T
 wanted=table['correct_0'][ids,table['guard'][ids,ka].astype(int),kb]
 answers={k:z[k]for k in z.files if k not in ['readA','readB','other','wrongOther']}
 answers['privateHistory']=raw[wanted]
 sides=dict(seed=s,keyA=(z['readA']==a).mean(),keyB=(z['readB']==b).mean(),nativeA=(np.linalg.norm(native-v[a],axis=-1)<=.1).mean(),nativeB=(np.linalg.norm(other-v[b],axis=-1)<=.1).mean(),groups=len(a)//8,visibleIdentical=1,wrongAddressKeepsB=(np.linalg.norm(z['wrongOther']-other,axis=-1)<1e-6).mean(),wrongAddressKeepsBSemantic=(np.linalg.norm(z['wrongOther']-v[b],axis=-1)<=.1).mean(),programs=n,protectedB=1,undoExact=1)
 results={}
 for key,val in answers.items():
  err=np.linalg.norm(val-v[truth],axis=1)[ix].reshape(n,64)
  exact=(err<=.10)
  m=dict(item=exact.mean(1),whole=exact.all(1),whole05=(err<=.05).all(1),all8=exact.reshape(n,8,8).all(2).mean(1),error=err.mean(1))
  if key in table.files:
   ok=table[key]==h['law']
   bad=h['law']!=h['wrong']
   m.update(table=ok.all((1,2)),preserve=((ok&~bad).sum((1,2))/12),repair=((ok&bad).sum((1,2))/4))
  results[key]=m
 return results,sides
def run():
 cache={};single=[];audits=[]
 for s in range(6101,6109):
  results,audit=check(s);audits.append(audit)
  for k,mm in results.items():
   row=dict(seed=s,method=k)
   for m,v in mm.items():cache.setdefault((k,m),[]).append(v);row[m]=np.mean(v)
   single.append(row)
  print(s,results['correct_0']['whole'].mean(),results['wrong_32']['whole'].mean(),flush=True)
 write('summary/private_audit.csv',audits)
 write('summary/private_seed.csv',single)
 rows=[];pairs=[]
 for k,mm in results.items():
  row=dict(method=k)
  for m in mm:
   v=np.array(cache[k,m],float)
   if m in ('whole','item'):
    row.update(interval(twoway(v,2000),m));row[m+'_worst']=v.mean(1).min()
   else:row[m]=v.mean()
  rows.append(row)
 for t in (0,4,8,16,32,64,128):
  x=np.array(cache['wrong_'+str(t),'whole'],float)-np.array(cache['none_'+str(t),'whole'],float)
  pairs.append(dict(budget=t,**interval(twoway(x),'gain')))
 write('summary/private.csv',rows);write('summary/private_pairs.csv',pairs)
 np.savez_compressed('raw/private_results.npz',**{k+'__'+m:np.array(v)for (k,m),v in cache.items()})
if __name__=='__main__':run()
