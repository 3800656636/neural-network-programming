"""No physical outcomes/positions/predictions-of-prior-demos enter mode discovery.
The only varying input is visual. Two-mode clustering and release orientation, then a
*single pre-existing NSM coordinate* (also a separate native comparator and a slot)."""
from base import *
from families import best,sil
from bank import fetch
def traces(key='cup',split='fit'):
 a=np.load(D/f'grip_{key}_{split}.npz');return tensors(a['x']),a['ids']
def actions(x):
 a=x.new_zeros(len(x),3,4,7);a[:,:,:,6]=1.;a[:,-1,:,1]=.32
 return a
def operate(m,x,program=None):
 p,h,g,s=m(x,actions(x),program)
 return p[:,-1],h,g[...,1],s
@torch.no_grad()
def collect(m,x):
 return tuple(torch.cat(out)for out in zip(*(operate(m,u)for u in x.split(8))))
def separate(v):
 # PCA of 144 local proposals. No selected patch index or image template provided.
 A=v.flatten(1);A=A-A.mean(0);e,U=torch.linalg.eigh(A@A.T)
 d=int((e>e.sum()*.05).sum());d=max(1,d)
 coords=(U[:,-d:]*e[-d:].sqrt()).cpu().double().numpy()
 c,y=best(coords,2)
 return y,sil(coords,y),float(e[-1]/e.sum())
def selector(a,y):
 # Maximize standardized separation against unlabeled mode membership.
 B=a.double();m0,m1=B[~y].mean(0),B[y].mean(0)
 std=torch.sqrt((B[~y].var(0)+B[y].var(0))*.5)
 score=((m1-m0).abs()/std.clamp_min(1.e-7));k=int(score.flatten().argmax())
 xyz=np.unravel_index(k,score.shape)
 v0=float(m0[xyz]);v1=float(m1[xyz])
 return dict(at=[int(i)for i in xyz],center=(v0+v1)*.5,sign=1 if v1>v0 else -1,scale=abs(v1-v0)*.5,effect=float(score[xyz]))
def bit(a,s):
 v=a[(slice(None),*s['at'])]
 return s['sign']*(v-s['center'])/max(1.e-9,s['scale'])
def scores(out,rule):
 p,h,g,s=out
 v=h[:,-1];x=(v-rule['base'])*rule['axis']
 return dict(mode=x.sum((1,2))/rule['norm'],neuron=bit(v,rule['neuron']),gate=bit(g[:,-1],rule['gate']),slot=bit(s,rule['slot']))
def loadrule(name='cup'):
 return torch.load(M/f'hold_{name}.pt',map_location='cuda',weights_only=True)
@torch.inference_mode()
def discover(name='cup'):
 m=getnet('tri')
 x,ids=traces(name,'fit');p,h,g,s=out=collect(m,x[:,:3]);after=collect(m,x[:,4:])
 raw=h[:,-1]
 labels,silhouette,first=separate(raw)
 y=torch.as_tensor(labels,device='cuda').bool()
 # Name the cluster that loses its defining pattern on release. Images after opening
 # are used only to orient the two training groups. Inference excludes them.
 r1,r0=raw[y].mean(0),raw[~y].mean(0);mid=(r1+r0)*.5
 delta=r1-r0
 opened=((after[1][:,-1]-mid)*delta).sum((1,2))
 if opened.median()>0:y=~y;delta=-delta
 norm=.5*delta.square().sum()
 rule=dict(name=name,base=mid,axis=delta,norm=norm,sha=digest(m))
 rule['neuron']=selector(raw,y);rule['gate']=selector(g[:,-1],y);rule['slot']=selector(s,y)
 # Where do changes to EARLY propositions mediate a later response?
 # A fixed set of sites ranked by class-conditional separation, learned without
 # physical supervisory signals. Natural donors are full centroids, not target scores.
 margin=(h[y].mean(0)-h[~y].mean(0)).square().mean(-1)/(h.var(0).mean(-1)+1.e-8)
 rule['sites']=margin[:4].mean(0).topk(32).indices
 rule['proto']=torch.stack([h[~y].mean(0),h[y].mean(0)])
 rule['means']=torch.stack([raw[~y].mean(0),raw[y].mean(0)])
 rule['sdev']=h.std(0)
 torch.save(rule,M/f'hold_{name}.pt')
 pred=scores(out,rule);rel=scores(after,rule)
 record=dict(sha=digest(m),count=len(x),population=int(y.sum()),silhouette=silhouette,pc1=first,
             roles={k:rule[k]for k in ['neuron','gate','slot']},sites=rule['sites'].tolist(),
             agreement={k:float(((v>0)==y).float().mean())for k,v in pred.items()},
             release_positive={k:float((v>0).float().mean())for k,v in rel.items()})
 print(record,flush=True);save(R/f'discover_{name}.json',record)
if __name__=='__main__':discover(*sys.argv[1:])
