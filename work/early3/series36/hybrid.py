"""Strict unseen combinations: remove speed adjectives on three of four directions before any matching."""
from relate import *
from scipy.cluster.hierarchy import fcluster,linkage
def best(left,right,k,perms):
 A=prob(counts(left,k));B=counts(right,k)
 return (B[perms[:,:,None],perms[:,None,:]]*np.log(A)[None]).sum((1,2))
def reduce_text(keys,L,chosen):
 directions,gi=np.unique([q[-1] for q in keys],return_inverse=True)
 # This is the only text handed to the learner.
 small=np.array([t if t[-1]==chosen else t[1:]for t in keys])
 return small[L]
def build(phrase,coarse,digest,source):
 # Align directions on the first half. The names of the other six refined commands do not occur.
 dirs,u=np.unique(np.array([w[-1]for w in phrase]),return_inverse=True)
 assert len(dirs)==4
 K=np.array(list(itertools.permutations(range(4))))
 cut=(len(u)-1)//2
 chosen=K[best(u[:cut+1],coarse[:cut+1],4,K).argmax()]
 # Split only one direction into its two observable senses. Test the two possible assignments using unused transitions.
 d=int(np.where(dirs==source)[0][0]);Z=chosen[d]
 ls=np.array([0 if q[0]=='慢' else 1 if q[0]=='快'else -1 for q in phrase])
 assert (np.where(u==d,ls>=0,ls<0)).all()
 return chosen,u,ls,d,dirs
def solve(phrase,b,g,e,source):
 match,u,ls,d,dirs=build(phrase,g[b],e,source)
 cut=(len(u)-1)//2
 L=u.copy();L[ls==1]=4
 observed=g[b].copy();r=np.where(g==match[d])[0]
 observed[b==r[1]]=4
 P=np.tile(np.append(match,4),(2,1));P[1,[d,4]]=P[1,[4,d]]
 score=best(L[cut:],observed[cut:],5,P)
 if score[1]>score[0]:r=r[::-1]
 length=np.linalg.norm(e,axis=1)
 # The supplied structure is that speed is an ordered distinction in effect magnitude, with no polarity supplied.
 reverse=length[r[1]]<length[r[0]]
 pairs=np.stack([np.where(g==j)[0]for j in match])
 ordered=np.array([z[np.argsort(length[z])]for z in pairs])
 if reverse:ordered=ordered[:,::-1]
 # Treat both modifiers as a shared relative displacement in the raw code space (additive analogy control).
 adiff=e[r[1]]-e[r[0]]
 analog=np.array([z if (e[z[1]]-e[z[0]])@adiff>=0 else z[::-1] for z in pairs])
 return dirs,d,dict(ordered=ordered,additive=analog,first=pairs),float(abs(score[0]-score[1]))
def run():
 for s in seeds:
  keys,data=read_side(s)
  e=np.load(f'raw/motif_{s}.npz')['effect']
  g=fcluster(linkage(e,method='complete',metric='cosine'),.05,'distance')-1
  source=[];pred=[];conf=[];corpus=[]
  for condition in ['Chinese','other']:
   for j in range(16):
    d=sorted(set(t[-1]for t in keys))[j%4]
    text=reduce_text(keys,data[condition][j],d)
    assert len(np.unique(text))==5
    if j<1:corpus.append(text)
    for l in [128,512,2048,8192]:
     dirs,donor,c,margin=solve(text[:l+1],data['motion'][j,:l+1],g,e,d)
     source.append(donor);conf.append(margin)
     pred.append(np.stack(list(c.values())))
  np.savez_compressed(f'raw/hybrid_{s}.npz',source=source,pred=pred,margins=conf,dirs=dirs,names=list(c),corpus=corpus)
def judge():
 from judge_relate import labels
 rows=[]
 for s in seeds:
  words,y,_=labels(s)
  z=np.load(f'raw/hybrid_{s}.npz')
  ref=np.array([[y[words.tolist().index(w+'向'+d)]for w in ['慢','快']] for d in z['dirs']])
  for i,(d,p,m) in enumerate(zip(z['source'],z['pred'],z['margins'])):
   for method,h in zip(z['names'],p):
    k=np.arange(4)!=d;correct=ref==h
    rows.append(dict(seed=s,world=(i//4)%16,group='shared'if i<64 else'independent',mode=method,n=[128,512,2048,8192][i%4],donor=d,score=m,seen=correct[d].mean(),new=correct[k].mean(),direction=(np.sort(ref,1)==np.sort(h,1)).all(1).mean(),newAll=correct[k].all(),all8=correct.all()))
 dump('summary/C3_hybrid_world.csv',rows)
 out=agg(rows,['group','mode','n'],['seen','new','direction','newAll','all8'])
 dump('summary/C3_hybrid.csv',out)
 for r in out:
  if r['group']=='shared'or r['n']==8192:print(r['group'],r['mode'],r['n'],np.round([r[k]for k in ['seen','new','direction','newAll','all8']],4))
if __name__=='__main__':run();judge()
