from relate import *
from collections import defaultdict
D=Path('../finance/premise/program15')
devices=[f'{a}_{s}_both'for s in (91,92)for a in ['att','cnn','gru']]
def score(p,future):
 mu,s=p[...,0],p[...,1]
 assert (s>0).all()
 nll=.968619589+np.log(s)+3*np.log1p(((mu-future)/s)**2/5)
 return nll
def meanblock(x):return x.reshape(-1,10,20).mean((1,2))
def boot(x,block,seed=461200,n=5000):
 t=len(x)
 a=np.random.default_rng(seed).integers(0,t,(n,(t+block-1)//block))
 idx=((a[:,:,None]+np.arange(block))%t).reshape(n,-1)[:,:t]
 return np.quantile(x[idx].mean(1),[.025,.975])
def main():
 d=np.load(D/'windows.npz')
 rows=[];logs=[];dataset={};effects=[]
 for model in devices:
  Z=np.load(f'raw/FN_keys_{model}.npz')
  p={k:np.load(f'raw/FN_{model}_{k}.npz')for k in ['val','main','extra']}
  keys=[k for k in p['val'].files if k not in ['condition','read']]
  lookup={k:score(p['val'][k],d['val'][10:]).mean()for k in keys}
  cond=[k for k in keys if k.startswith('prog_')]
  jobs=['base']+cond
  chosen=dict(tuneInternal=min(jobs,key=lookup.get),forcedInternal=min(cond,key=lookup.get),
              tuneOutput=min(['base']+[k for k in keys if k.startswith('output_')],key=lookup.get),
              tuneGlobal=min(['base']+[k for k in keys if k.startswith('scale_')],key=lookup.get))
  effects.append(dict(model=model,K=len(Z['centers']),smallerID=int(Z['dec']),largerID=int(Z['inc']),down=Z['effects'][int(Z['dec'])].mean(),up=Z['effects'][int(Z['inc'])].mean(),**chosen))
  for split in ['main','extra']:
   hist=d[split][:-10]
   # 10 series per block, 20 consecutive observation dates. Forecast starts at the first following date.
   y=d[split][10:]
   assert len(hist)==len(y)
   dates=d[split+'days']
   prior=p[split];h=prior['condition']
   base=prior['base'];pr={k:prior[k].astype(float)for k in keys}
   for key,k in chosen.items():pr[key]=pr[k]
   # Prediction made first. Only after that is the next observation used to update the selection distribution.
   loss=np.zeros(len(jobs));bank=np.stack([pr[k]for k in jobs])
   pred=np.empty_like(pr['base']);weights=[]
   for j in range(len(y)//10):
    sl=slice(j*10,(j+1)*10)
    w=softmax(-20*loss);weights.append(w)
    pred[sl]=np.tensordot(w,bank[:,sl],axes=1)
    obs=score(bank[:,sl],y[sl]).mean((1,2))
    loss+=obs-obs[0]
   pr['online']=pred
   dataset[model+'_'+split+'_weights']=np.array(weights)
   for key,q in pr.items():
    v=meanblock(score(q,y));g=meanblock(score(base,y))-v
    g=meanblock(score(base.astype(float),y))-v
    direction=(q[...,1].mean(1)>base.astype(float)[...,1].mean(1))
    action=direction==h
    change=(q[...,1].mean(1)!=base.astype(float)[...,1].mean(1))
    acc=(action*change+.5*(~change)).mean()
    rows.append(dict(model=model,split=split,method=key,blocks=len(v),nll=v.mean(),gain=g.mean(),mae=np.mean(abs(q[...,0]-y)),scale=np.mean(q[...,1]),condRead=np.mean(h==prior['read']),command=acc))
    if key in ['base','prog_1_0.5','prog_3_0.5','prog_9_0.5','inverted','premise','other','online','tuneInternal','forcedInternal','tuneOutput','tuneGlobal','history','wide','narrow','output_0.05']:
     dataset[model+'_'+split+'_'+key]=g
     for j,a in enumerate(g):logs.append(dict(model=model,split=split,method=key,origin=int(dates[j,-1]),first=int(dates[j+1,0]),last=int(dates[j+1,-1]),nll=v[j],gain=a))
 dump('summary/H_finance_keys.csv',effects)
 dump('summary/H_finance_blocks.csv',logs)
 dump('summary/H_finance_seed.csv',rows)
 main=agg(rows,['split','method'],list(rows[0])[3:])
 for r in main:
  ks=[model+'_'+r['split']+'_'+r['method']for model in devices]
  if ks[0]in dataset:
   v=np.stack([dataset[k]for k in ks]).mean(0)
   for l in [1,3,6,12]:
    lo,hi=boot(v,l);r[f'lo{l}']=lo;r[f'hi{l}']=hi
   r['modelsBetter']=sum(dataset[k].mean()>0 for k in ks)
 dump('summary/H_finance.csv',main)
 np.savez_compressed('raw/FN_eval.npz',**dataset)
 for r in main:
  if 'lo6'in r and r['split']=='main':print(r['method'],np.round([r[k]for k in ['nll','gain','lo6','hi6','command']],5))
if __name__=='__main__':main()

