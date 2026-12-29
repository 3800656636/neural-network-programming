"""Grade only after the independent solver has fixed all its results."""
from voice_search import *
def key_labels():
 return np.stack([np.load(f'data/voiceGrader_{i}.npz')['V'] for i in range(6)])
def ideal(cases,labels):
 # Diagnostic, deliberately supervised: assign true digit labels to the first 300 only.
 tables=[];typed=[]
 for case in cases:
  X=case['items'];y=labels[case['fold'],:300]
  center=np.stack([X[:300][y==q].mean(0)for q in range(10)])
  tables.append(cdist(center,center))
  typed.append(cdist(X,center).argmin(1))
 result=match(np.stack(tables))
 np.savez_compressed('raw/Vblind_oracle.npz',**result,typed=np.stack(typed))
 return result['candidates'][:,:,0],np.stack(typed)
def confusion(a,b):
 return np.bincount(a.astype(int)*10+b,minlength=100).reshape(10,10)
def all_permutations(groups):
 keys=list(groups);mats=np.stack([groups[k]for k in keys])
 threshold=mats.trace(axis1=1,axis2=2)
 hist=np.zeros((len(keys),1201),int)
 for p in blocks():
  shape=(len(mats),len(p))
  z=np.zeros(shape,dtype='i2')
  for j in range(10):z+=mats[:,j,p[:,j]].astype('i2')
  for ix,v in enumerate(z):hist[ix]+=np.bincount(v,minlength=1201)
 assert (hist.sum(1)==factorial(10)).all()
 table=[]
 for h,(case,key) in enumerate(keys):
  t=threshold[h];a=hist[h].cumsum()
  table.append(dict(model=case,mode=key,n=1200,accuracy=t/1200,correct=t,pExact=hist[h,t:].sum()/factorial(10),null95=np.searchsorted(a,factorial(10)*.95)/1200))
 return table
def run():
 db=dense('raw/Vblind.npz')
 labels=key_labels()
 oracle,ys=ideal(trials(),labels)
 out=[];null={};raw=[]
 for l,model in enumerate(db['model']):
  fold=db['fold'][l];ids=db['ids'][l]
  y=labels[fold]
  training=confusion(ids[:300],y[:300])
  row,col=linear_sum_assignment(-training)
  assert np.array_equal(row,np.arange(10))
  def assess(mode,pred,anchors=0,optimal=1,diagnostic=False):
   mat=confusion(pred[300:].astype(int),y[300:])
   if anchors==0:
    null.setdefault((model,mode),np.zeros((10,10),int))
    null[(model,mode)]+=mat
   out.append(dict(model=model,mode=mode,anchors=anchors,fold=fold,diagnostic=int(diagnostic),n=200,
                   score=np.trace(mat)/200,topCount=optimal))
   raw.append(mat)
  assess('namedByLabel',col[ids],diagnostic=True)
  assess('supervisedGroup',ys[l],diagnostic=True)
  assess('sourceKRR',np.load(f'raw/voiceReaders_{fold}.npz')[('raw'if model=='mel'else model)+'_rbf'][1].argmax(1))
  for j,mode in enumerate(db['graphs']):
   if 0<j<len(oracle):
    assess('givenGroups_'+mode,oracle[j,l][ys[l]],diagnostic=True)
   for h,a in enumerate(PANEL):
    m=db['count'][l,h]
    if not j:
     marginal=db['frequency'][l,h]/m
     exact=(marginal[ids[300:],y[300:]]).mean()
     out.append(dict(model=model,mode='freeExpectation',anchors=a,fold=fold,diagnostic=0,n=200,score=exact,topCount=m))
     raw.append(np.zeros((10,10),int))
    word=db['candidates'][j,l,h]
    assess(mode,word[ids],a,m)
 np.savez_compressed('raw/Vblind_items.npz',mat=np.stack(raw))
 write('summary/V_unpaired_folds.csv',out)
 index={}
 for item in out:
  k=(item['model'],item['mode'],item['anchors'])
  index.setdefault(k,[]).append(item)
 avg=[]
 for (model,mode,h),items in index.items():
  assert len(items)==6
  scores=[v['score']for v in items]
  avg.append(dict(model=model,mode=mode,anchors=h,mean=np.mean(scores),minimum=min(scores),maximum=max(scores),ties=np.median([v['topCount']for v in items]),folds=len(items)))
  if model=='self'and(h==0 or mode in ['sound','source','freeExpectation']):print(avg[-1],flush=True)
 write('summary/V_unpaired.csv',avg)
 write('summary/V_unpaired_null.csv',all_permutations(null))
if __name__=='__main__':run()
