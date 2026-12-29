"""Small role lexicon vs a transition graph from anonymized native responses.
The dictionary provides language-side event order priors, not image/word pairs.
The words describe the closed-set motor roles supplied in the vocabulary. Object names remain ambiguous.
"""
from mode import *
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
import json
L=Path('lab');R=L/'record'
def dump(p,y):
 p.write_text(json.dumps(y,ensure_ascii=False,indent=1,default=lambda x:x.tolist() if isinstance(x,np.ndarray)else x.item()),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def best(x,k,seed):
 return min([kmeans2(x,k,minit='++',seed=seed+j,iter=40) for j in range(12)],key=lambda r:np.square(x-r[0][r[1]]).sum())
def silhouette(x,y):
 d=cdist(x,x);s=[]
 for k in range(len(x)):
  a=d[k,y==y[k]].sum()/max(1,(y==y[k]).sum()-1)
  b=min(d[k,y==t].mean()for t in np.unique(y)if t!=y[k])
  s.append((b-a)/max(1e-12,a,b))
 return np.mean(s)
def transform(x,index,mu,Q):
 f=(x-mu)@Q
 return np.stack([f[i].mean(0) for i in groups(index)])
# Discrete event paths over four coarse phases. A final release may be censored.
TERMS={
 '移放':dict(text='先靠近，随后夹持物体移动，到达目标时释放',states=['0011','0010'],aliases=['搬放','放入']),
 '推合':dict(text='靠近后通过持续推进完成关闭，夹具无须改变开合',states=['0000'],aliases=['推闭','合上']),
 '持续夹持':dict(text='从一开始持续夹住物体',states=['1111'],aliases=[]),
 '松开后撤':dict(text='先持物，随后释放并退离',states=['1100'],aliases=[]),
 '短夹即松':dict(text='靠近后立即短夹，很快释放再离开',states=['0100'],aliases=[]),
 '末端抓停':dict(text='先移动，到终点才夹住并停止',states=['0001'],aliases=[]),
 '反复夹放':dict(text='间断切换夹持状态',states=['0101'],aliases=[])}
WORDS=list(TERMS)
def asgraph(bits):
 # Eight nodes, phase crossed with a binary mode. Directed edges link adjacent phases.
 # Soft graph is mean across unpaired trajectories in the family.
 X=np.stack([1-bits,bits],-1);H=np.zeros((8,8))
 for j in range(4):
  H[j*2:j*2+2,j*2:j*2+2]=np.diag(X[j])
  if j<3:H[j*2:j*2+2,j*2+2:j*2+4]=np.outer(X[j],X[j+1])
 return H
def wordgraph(spec):
 return np.mean([asgraph(np.array(list(s),float))for s in spec['states']],0)
def sequence(bits):
 return np.array([part.mean()for part in np.array_split(bits,4)])
def evaluate_graph(nodes):
 word=np.stack([wordgraph(t)for t in TERMS.values()])
 diff=nodes[:,None]-word[None]
 cost=(diff**2).sum((2,3))
 u,v=linear_sum_assignment(cost)
 return cost,v
def discover(key):
 ix,x=V(key);mu,Q,vals=basis(x,ix)
 d=int(np.clip((vals>.8).sum(),2,8));Q=Q[:,:d]
 Y=transform(x,ix,mu,Q)
 cand=[best(Y,k,seed=338 if key=='A'else 907)for k in (2,3,4,5)]
 scores=[float(silhouette(Y,y))for c,y in cand]
 c,lab=cand[np.argmax(scores)]
 # Do not share cluster numbers across networks.
 order=np.argsort(c[:,0]);c=c[order];lab=np.argsort(order)[lab]
 cm,q,offset,separation=twostate(x,ix)
 assert separation>0
 r=(x-cm)@q-offset
 if np.mean(r[ix[:,1]==0]>0)>.5:r*=-1;q=-q;offset=-offset
 def infer(split):
  ii,xx=V(key,split)
  z=transform(xx,ii,mu,Q)
  ids=cdist(z,c).argmin(1);val=(xx-cm)@q-offset
  events=[(val[i]>0).astype(np.uint8) for i in groups(ii)]
  return ids,events
 mode=[(r[i]>0).astype(np.uint8)for i in groups(ix)]
 occ=np.stack([sequence(s)for s in mode])
 seqs=np.stack([asgraph(t)for t in occ])
 node=np.stack([seqs[lab==j].mean(0)for j in range(len(c))])
 cost,indices=evaluate_graph(node)
 names=[WORDS[i]for i in indices]
 bootstrap=np.random.default_rng(988)
 boots=[]
 for _ in range(500):
  rep=np.stack([seqs[bootstrap.choice(np.where(lab==j)[0],int((lab==j).sum()))].mean(0)for j in range(len(c))])
  boots.append(evaluate_graph(rep)[1])
 tree=np.load(M/f'view_{key}_fit.npz')
 E=tree['energy'].astype('d').sum(0);n=tree['count'].sum(0)
 share=[]
 for k in (5,20,60,180):
  signal=E.reshape(k,-1).sum(1);count=n.reshape(k,-1).sum(1)
  share.append(dict(share=signal/signal.sum(),counts=count,lift=(signal/signal.sum())/(count/count.sum())))
 rec=dict(key=key,native_dimension=d,autocorrelation=vals,silhouette=scores,sizes=np.bincount(lab),separation=separation,phase=np.stack([occ[lab==j].mean(0)for j in range(len(c))]),nodes=node,cost=cost,terms=WORDS,proposals=names,bootstrap=(np.array(boots)==indices).mean(0),relative_support=softmax(-cost,axis=1),influence=share,ambiguous=['不切换夹具的其他连续动作不能仅靠切换图与推合区分','碗、抽屉等名词缺少独立证据'])
 for split in ['fit','dev','audit']:
  ids,events=infer(split)
  rec[split]=dict(ids=ids,mode=events)
  if split=='fit':assert np.array_equal(ids,lab)
 np.savez(M/f'basis_{key}.npz',mu=mu,Q=Q,c=c,cm=cm,q=q,offset=offset)
 dump(M/f'align_{key}.json',rec)
 print(key,d,np.round(scores,3),names,rec['phase'].round(2),rec['bootstrap'],share[0]['share'].round(3))
 print(cost.round(2))
if __name__=='__main__':
 dump(L/'plan/terms.json',TERMS)
 for key in 'AB':discover(key)

