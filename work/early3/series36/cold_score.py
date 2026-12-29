from stats36 import *
def raw(s):
 h=np.load(f'data/soft_vault_{s}.npz')
 p=np.load(f'raw/cold_reply_{s}.npy',mmap_mode='r')
 out=[];correct=[]
 vec=h['vectors'];truth=vec[h['answer']];idx=h['restore'];q=np.load(f'raw/cold_safety_{s}.npy')
 other=np.linalg.norm(q-vec[h['keyB']],axis=-1)
 assert (other<=.1).all()
 for i,x in enumerate(p):
  e=np.linalg.norm(x-truth,axis=-1)[idx].reshape(256,64)
  ok=e<=.1
  correct.append(ok.all(1))
  out.append(dict(seed=s,bank=i,item=ok.mean(),whole=ok.all(1).mean(),strict=(e<=.05).all(1).mean(),p95=np.quantile(e,.95),error=e.mean(),keepB=(other<=.1).mean()))
 return out,np.stack(correct)
def run():
 panels=[];stored={}
 for s in range(6101,6109):
  rows,mat=raw(s)
  panels.extend(rows);stored['s'+str(s)]=mat
 write('summary/cold_replay.csv',panels)
 np.savez_compressed('raw/cold_aggregate.npz',**stored)
 score={(a['seed'],a['bank']):a for a in panels};g={}
 for meta in read('summary/cold_scenarios.csv'):
  x=score[int(meta['seed']),int(meta['bank'])]
  indices=['relation','observations','method','source','teacher','joint','write']
  k=tuple(meta[m]for m in indices)
  g.setdefault(k,[]).append(x)
 combos=[]
 for fields,rs in g.items():
  intro=dict(zip(indices,fields))
  vals=dict(count=len(rs),nMachines=len(set(x['seed']for x in rs)),nBooks=len(set((x['seed'],x['bank'])for x in rs)),**{m:np.mean([r[m]for r in rs])for m in ('item','whole','strict','error','keepB')})
  vals['passAll256']=np.mean([r['whole']==1 for r in rs])
  vals['min']=min(r['whole']for r in rs)
  combos.append({**intro,**vals})
 write('summary/cold.csv',combos)
 for c in combos:
  if c['relation']=='shared'and c['source']=='canonical'and c['method']=='ordered' or c['teacher']=='chat'and c['joint']=='1':
   print(*(c[t]for t in indices),*(round(c[k],4)for k in ['item','whole','strict','passAll256']),flush=True)
if __name__=='__main__':run()
