from stats36 import *
from frozen_numpy import *
def controls(s,c,d,idx):
 a=dense(f'models/extra30_{s}_{idx}.npz')
 ref=a['raw']
 def lookup(k,reshape=False):
  if reshape:
   z=unit(k.reshape(128,2,30,72))@unit(a['center']).T
  else:z=2*k@ref.T-(ref**2).sum(1)
  i=z.argmax(3)
  j=np.arange(128)[:,None]
  b=a['guard'][j,i[:,0]].astype(int)
  out=a['targets'][j[:,:,None],b[:,:,None],i[:,1,None]]
  return ref[out],out
 y,_=lookup(a['delta'])
 k,out=lookup(d['p'],True)
 content=execute(c['write'],d)[out]
 return dict(rawExtra=y,summaryTable=k,hardInternal=content)
def run():
 names=[];rows=[];play=[];saved={};scores={};grid=[];allbook=[]
 for s in range(6201,6209):
  v=dense(f'data/words30/truth_{s}.npz');meta=dense(f'data/words30/vault_{s}.npz')
  tr=dense(f'raw/terms_{s}.npz');book=dense(f'models/terms_{s}.npz')
  mat=np.bincount(30*tr['held']+meta['held'],minlength=900).reshape(30,30)
  addr=mat.argmax(1)
  assert len(np.unique(addr))==30
  gold=v['actual'][addr]
  words=np.load(f'data/words30/language_{s}.npz')['words']
  for j,row in enumerate(mat):
   names.append(dict(seed=s,slot=j,count=row.sum(),purity=row.max()/row.sum(),matched=words[gold[j]],rawForecastError=np.linalg.norm(book['raw'][j]-meta['vectors'][addr[j]])))
  replies=dense(f'raw/play30_{s}.npz')
  key=np.load(f'raw/index30_{s}.npz')['cert'];z=dense(f'raw/resolve30_{s}.npz')
  P=dense(f'models/pack30_{s}.npz')
  target=meta['vectors'][v['answer'][64:]]
  safe=np.linalg.norm(replies['B']-meta['vectors'][v['kB'][64:]],axis=-1)
  test=np.linalg.norm(replies['A']-meta['vectors'][v['kA'][64:]],axis=-1)
  for idx in np.unique(key[key>=0]):
   data={k.rsplit('_',1)[0]:arr for k,arr in replies.items()if k.endswith('_'+str(idx))}
   data['original']=replies['A'][:,:,None]
   data.update(controls(s,book,P,idx))
   for k,out in data.items():
    e=np.linalg.norm(out-target,axis=-1)
    assert e.shape==(128,30,30)
    score=dict(seed=s,bank=idx,variant=k,item=(e<=.1).mean(),whole=(e<=.1).all((1,2)).mean(),strict=(e<=.05).all((1,2)).mean(),error=e.mean(),e99=np.quantile(e,.99),worst=e.max(),B=(safe<=.1).mean(),nativeA=(test<=.1).mean())
    play.append(score)
    saved[f's{s}_{idx}_{k}']=e.astype('f')
    if k=='main':scores[s,idx]=score
  for j,mode in enumerate(z['mode']):
   y=z['code'][j]
   ok=(y==gold)
   r=dict(seed=s,panel=z['panel'][j],mode=mode,status=z['status'][j],queries=z['queries'][j],unique=z['unique'][j],solutions=z['solutions'][j],score=ok.mean(),all=int(ok.all()),false=int(not ok.all()and z['unique'][j]),**{f:scores[s,key[j]][f]if key[j]>=0 else 0. for f in ['item','whole','strict']})
   rows.append(r)
   if mode=='active':allbook.append(dict(seed=s,panel=z['panel'][j],matched=int(ok.sum()),count=len(y),answer=' '.join(map(str,y))))
  print('seed',s,play[-len(data)],flush=True)
 write('summary/L30_words.csv',names);write('summary/L30_match.csv',allbook)
 write('summary/L30_cases.csv',rows);write('summary/L30_play_seed.csv',play)
 np.savez_compressed('raw/L30_item.npz',**saved)
 final=[]
 for mode in sorted(set(r['mode']for r in rows)):
  a=[r for r in rows if r['mode']==mode]
  r=dict(mode=mode,cases=len(a))
  for k in ['queries','unique','solutions','score','all','false','item','whole','strict']:
   x=np.array([v[k]for v in a]).reshape(8,64)
   if k in ['all','whole']:r.update(interval(twoway(x),'book'if k=='all'else k))
   else:r[k]=x.mean()
  for k in ['multiple','conflict','incompatible','partialGuard','partialActions']:r[k]=np.mean([v['status']==k for v in a])
  print(mode,*[round(r[q],5)for q in ['queries','solutions','book','whole','false']])
  final.append(r)
 write('summary/L30.csv',final)
 ref=np.array([r['all']for r in rows if r['mode']=='active']).reshape(8,64)
 write('summary/L30_pairs.csv',[dict(versus=v['mode'],**interval(twoway(ref-np.array([r['all']for r in rows if r['mode']==v['mode']]).reshape(8,64)),'gap'))for v in final])
 table=[]
 for k in sorted(set(r['variant']for r in play)):
  a=[r for r in play if r['variant']==k]
  table.append(dict(mode=k,n=len(a),**{l:np.mean([z[l]for z in a])for l in list(a[0])[3:]},worstEver=max(z['worst']for z in a)))
 write('summary/L30_play.csv',table)
if __name__=='__main__':run()

