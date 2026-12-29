from relate import *
import json
def run():
 rows=[];groups=defaultdict(list)
 for src in ['ring','further','strongA','AextraGPU']:
  for f in sorted(Path('raw',src).glob('*.json')):
   info=json.loads(f.read_text());d=np.load(f.with_suffix('.npz'));y=d['trace']
   name=info['net'];groups[src,name].append(y)
   r=dict(panel=src,name=name,seed=info['seed'],device=info['device'],params=info['params'],updates=info['steps'],sec=info['trainsec'],lastLoss=info['loss'][-1][1])
   for i in range(4):
    arr=d[f'op{i}']
    r[f'op{i}']=arr[:,2].mean();r[f'target{i}']=arr[:,0].mean();r[f'other{i}']=arr[:,1].mean()
    if i:r[f'nontrivial{i}']=arr[d[f'op{i}_diff'],2].mean()
   for length in [1,2,4,8,16]:
    v=y[:length].all(0)
    r[f'L{length}']=v[:,2].mean();r[f'otherL{length}']=v[:,1].mean()
   rows.append(r)
 dump('summary/A_seed.csv',rows)
 out=agg(rows,['panel','name','device'],list(rows[0])[4:])
 for r in out:
  ok=np.array(groups[r['panel'],r['name']])[:,:8,:,-1].all(1)
  r['L8min']=ok.mean(1).min();r['L8max']=ok.mean(1).max()
 dump('summary/A.csv',out)
 pairs=[]
 for key,ys in groups.items():
  if len(ys)!=3:continue
  a=np.array(ys)[:,:8,:,-1].all(1)
  for ref in ['full','state','dual','competition','transformer']:
   if len(groups['ring',ref])!=3:continue
   b=np.array(groups['ring',ref])[:,:8,:,-1].all(1)
   if a.shape!=b.shape:continue
   diff=a.astype(float)-b;per=diff.mean(0)
   x,cts=np.unique(np.round(per,6),return_counts=True)
   boot=np.random.default_rng(71231).multinomial(len(per),cts/len(per),5000)@x/len(per)
   lo,hi=np.quantile(boot,[.025,.975])
   pairs.append(dict(panel=key[0],name=key[1],vs=ref,gap=per.mean(),lo=lo,hi=hi,seedsWon=np.sum(diff.mean(1)>0)))
 if pairs:dump('summary/A_delta.csv',pairs)
 for v in sorted(out,key=lambda x:-x['L8']):
  print(v['name'],v['nUnits'],np.round([v[k]for k in ['op0','op1','op2','op3','nontrivial3','L8','L8min','L8max','L16']],3))
if __name__=='__main__':run()
