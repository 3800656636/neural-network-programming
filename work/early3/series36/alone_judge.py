from stats36 import *
def score(s):
 v=np.load(f'data/closed_vault_{s}.npz')
 src=np.load(f'raw/closed_frozen_{s}.npz')
 prog=np.load(f'models/closed_array_{s}.npz')
 alg=np.load(f'raw/closed_alignment_{s}.npz')
 g,bad,case,vec=v['mapping'],v['corrupt'],v['which'],v['vectors']
 assert len(np.unique(g,axis=0))==256 and (g!=np.arange(8)).all() and ((g!=bad).sum(1)==2).all()
 for f,k in [(f'raw/teach_{s}.npz','rules'),(f'raw/caldrift_{s}.npz','program')]:
  other=np.load(f)[k]
  assert not set(map(tuple,g))&set(map(tuple,other))
 r=g.repeat(8,axis=0)
 y=v['starts'].reshape(-1);labels=[];history=[]
 for j in range(128):
  history.append(y)
  y=r[np.arange(len(r)),y]
  labels.append(vec[y])
 hist=np.stack(history);target=np.stack(labels);out={}
 for key in prog.files:
  if key=='raw':continue
  ans=prog[key]
  index=src[key+'_addr'];z=src[key+'_delta'];n=len(z)
  assert n in (16,128) and np.isfinite(z).all()
  err=np.linalg.norm(z.astype('d')-target[:n],axis=-1).reshape(n,256,8)
  num=0 if key.startswith('raw') else int(key.split('_')[-1])
  hit=np.take_along_axis(bad!=g,case[:,:num],1)
  correct=ans==g
  w=dict(pass16=(err[:16]<=.10).all((0,2)),pass16_05=(err[:16]<=.05).all((0,2)),first=(err[0]<=.10).mean(1),start16=(err[:16]<=.10).all(0).mean(1),readFirst=(index[0]==hist[0]).reshape(256,8).mean(1),read16=(index[:16]==hist[:16]).reshape(16,256,8).mean((0,2)),table=correct.all(1),edge=correct.mean(1),repairs=(correct&(g!=bad)).sum(1)/2,protected=(correct&(g==bad)).sum(1)/6,touched=hit.any(1),endpoint16=(np.linalg.norm((z[:16]-target[:16]).sum(0),axis=-1).reshape(256,8)<=.1).mean(1))
  if n==128:
   dist=np.linalg.norm((z-target).sum(0),axis=-1).reshape(256,8)
   w.update(pass128=(err<=.1).all((0,2)),endpoint128=(dist<=.1).mean(1),all8endpoint128=(dist<=.1).all(1),meanErr128=dist.mean(1))
  out[key]=w
 fb={'seed':s,'inputs':(case==alg['ori']).mean(),'outcomes':(np.take_along_axis(g,case,1)==alg['goal']).mean(),'cases':case.size,'excluded':int(v['excluded']),'sameSymbolsEqual':int(np.array_equal(prog['correct_0'],prog['sameSymbols_0'])),'identityBefore':(prog['correct_0']==g).all(1).mean()}
 return out,fb
def run():
 allrows={};rows=[];fb=[]
 for s in range(6101,6109):
  ww,cc=score(s);fb.append(cc)
  for k,d in ww.items():
   rows.append(dict(seed=s,method=k,**{kk:np.mean(v)for kk,v in d.items()}))
   for m,v in d.items():allrows.setdefault((k,m),[]).append(v)
  print(s,cc,flush=True)
 write('summary/closed_seed.csv',rows);write('summary/closed_audit.csv',fb)
 per=[];storage={}
 for k in ww:
  row=dict(method=k);terms=list(ww[k])
  for m in terms:
   a=np.array(allrows[k,m],float);storage[k+'__'+m]=a
   row[m]=a.mean()
   if m in ['pass16','pass128','endpoint128','protected','table','first']:
    row.update(interval(twoway(a,r=1800),m))
    row[m+'_minSeed']=a.mean(1).min()
  per.append(row)
 write('summary/closed.csv',per);np.savez_compressed('raw/closed_results.npz',**storage)
 pairs=[]
 for t in (0,2,4,8,16,32,64):
  for a,b in [('wrong','none'),('wrongFree','noneFree'),('wrong','wrongFree'),('none','noneFree')]:
   x=storage[f'{a}_{t}__pass16']-storage[f'{b}_{t}__pass16']
   pairs.append(dict(observations=t,a=a,b=b,**interval(twoway(x),'effect')))
 write('summary/closed_pairs.csv',pairs)
if __name__=='__main__':run()
