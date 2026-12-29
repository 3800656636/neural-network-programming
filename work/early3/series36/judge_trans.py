from relate import *
def judge():
 rows=[];allheads=[]
 for file in sorted(Path('raw').glob('trans_*.npz')):
  _,s,variant,train,num=file.stem.split('_');d=np.load(file)
  ids=d['ids'];voc=np.load(f'data/judge_stories_{s}.npz')['vocabulary'];index=np.argsort(voc);v=np.load(f'data/vault_{s}.npz')
  gt=np.argsort(index)[v['test']];actual=ids[gt]
  desired=v['movement'][index]@v['axes']
  assert (voc[index]==d['keys']).all()
  for part,subset in [('seen',~d['hold']),('new',d['hold'])]if train=='six' else [('all',np.ones(8,dtype=bool))]:
   j=subset[gt]
   for mode in ['known','alias','alias2']:
    read=d[mode+'_read'][j]==actual[j]
    row=dict(seed=s,variant=variant,train=train,numlex=num,group=part,vocab=mode,nRead=int(j.sum()),nWrite=int(subset.sum()),read=read.all(1).mean(),direction=read[:,0].mean(),speed=read[:,1].mean())
    for kind in ['direct','snap']:
     estimate=d[mode+'_'+kind]
     dist=np.linalg.norm(estimate[:,None]-desired[None],axis=2)
     guess=dist.argmin(1);row[kind+'Name']=(guess==np.arange(8))[subset].mean()
     row[kind+'OK']=(np.diag(dist)[subset]<=.1).mean()
     row[kind+'Err']=np.diag(dist)[subset].mean()
     for i in np.where(subset)[0]:allheads.append({k:row[k]for k in list(row)[:6]}|dict(kind=kind,word=d['keys'][i],guess=d['keys'][guess[i]],err=dist[i,i]))
    rows.append(row)
 dump('summary/C4_seed.csv',rows);dump('summary/C4_words.csv',allheads)
 out=agg(rows,['variant','train','numlex','group','vocab'],list(rows[0])[8:]);dump('summary/C4.csv',out)
 for r in out:
  if r['vocab']=='known' or r['group']=='all':print(*list(r.values())[:5],np.round([r[k]for k in ['read','directName','directOK','snapOK']],4))
if __name__=='__main__':judge()
