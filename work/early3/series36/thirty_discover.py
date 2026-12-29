"""Find anonymous functional clusters among three rounds of unlabelled proposals."""
from frozen_numpy import *
from stats36 import *
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def part(y,threshold):
 pairs=cKDTree(y).query_pairs(float(threshold),output_type='ndarray')
 graph=coo_matrix((np.ones(len(pairs),'u1'),(pairs[:,0],pairs[:,1])),shape=(len(y),len(y)))
 count,labels=connected_components(graph,directed=False)
 clusters=np.flatnonzero(np.bincount(labels)>=max(8,len(y)//512))
 return labels,clusters
def calibrate(x,y,d):
 x=x.copy();U=np.eye(72,dtype='f')*.01
 for j in range(3):
  e=y-execute(x,d)
  pos=execute(x[:,None]+U,d)
  neg=execute(x[:,None]-U,d)
  jac=((pos-neg)/.02).reshape(-1,72,12)
  inv=jac.swapaxes(1,2)@jac+.0001*np.eye(12,dtype='f')
  x+=(jac@np.linalg.solve(inv,e[:,:,None]))[:,:,0]
 return x
def discover(s):
 d=dense(f'models/letters_{s}.npz')
 data=dense(f'data/words30/camera_{s}.npz')
 assert np.max(np.abs(sensor(data['train'][:512],d)-d['first']))<2.e-5
 a=data['discover']
 p=sensor(a,d);effect=execute(p,d)
 risk=np.linalg.norm(a[:,2]-a[:,1]-effect,axis=1)
 threshold=2.5*np.median(risk)
 labels,K=part(effect,threshold)
 key=np.stack([p[labels==j].mean(0).flatten()for j in K])
 Q=unit(key); gap=1-(Q@Q.T-np.eye(len(Q))).max()
 assert gap>0
 target=[];sel=[]
 for stage in ('discover','feedback','train'):
  for x in np.array_split(data[stage],8):
   words=sensor(x,d).reshape(-1,72)
   i=(unit(words)@Q.T).argmax(1)
   target.append((x[:,2]-x[:,0])/2);sel.append(i)
 target=np.concatenate(target);sel=np.concatenate(sel)
 means=np.stack([target[sel==j].mean(0)for j in range(len(Q))])
 out=calibrate(key,means,d)
 scale=np.float32(np.log((len(Q)-1)*1000)/gap)
 x=data['held'];emb=sensor(x,d).reshape(-1,72)
 est=(unit(emb)@Q.T).argmax(1)
 resid=np.linalg.norm(execute(emb,d)-(x[:,2]-x[:,1]),axis=1)
 raw=np.linalg.norm(execute(key[est],d)-(x[:,2]-x[:,1]),axis=1)
 repl=np.linalg.norm(execute(out[est],d)-(x[:,2]-x[:,1]),axis=1)
 np.savez_compressed(f'models/terms_{s}.npz',key=Q,center=key,write=out,scale=scale,raw=means)
 np.savez_compressed(f'raw/terms_{s}.npz',all=p,labels=labels,retained=K,held=est,original=resid,plain=raw,rewrite=repl)
 r=dict(seed=s,found=len(K),threshold=threshold,dropped=np.sum(~np.isin(labels,K)),gap=gap,scale=scale,native=resid.mean(),raw=raw.mean(),written=repl.mean(),p99=np.percentile(repl,99),short=repl.max())
 print(s,len(K),threshold,scale,r['dropped'],resid.mean(),repl.mean(),flush=True)
 return r
if __name__=='__main__':
 ids=[int(x)for x in sys.argv[1:]]or list(range(6201,6209))
 rows=[discover(i)for i in ids]
 if 6200 not in ids:write('summary/L30_banks.csv',rows)
