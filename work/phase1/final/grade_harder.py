from grade import *
from registry import sha
from scipy.optimize import linear_sum_assignment
@torch.inference_mode()
def run(t,split):
 for k,h in read(P/'lock_harder.json').items():assert sha(Path('final')/k)==h
 x,ids=traces(t,split);m=getnet('tri');rule=loadrule(t)
 assert len(ids)==(96 if split=='stop' else 120)and digest(m)==rule['sha']
 out=collect(m,x[:,:3]);r=scores(out,rule);orient=read(M/f'orientation_{t}.json')['sign']
 u={k:orient*v.cpu().numpy()for k,v in r.items()}
 u['fixed']=orient*rule['gate']['sign']*(out[2][:,-1,rule['gate']['at'][0]].cpu().numpy()-.5)
 u['transfer91']=.5-out[2][:,-1,91].cpu().numpy()
 y=gold(ids,split);v=np.array([a['held']for a in y]);w=np.array([a['aperture']for a in y])
 u['width']=w-.009;u['command']=np.ones(len(v))
 ans=dict(ids=ids.tolist(),labels=v.tolist(),values={k:f.tolist()for k,f in u.items()},all={k:table(v,p)for k,p in u.items()})
 print(t,split,len(v),int(v.sum()),'rates',[(k,z['TP'],z['FP'],round(z['bal'],3))for k,z in ans['all'].items()],flush=True)
 if v.any()and not v.all():
  a,b=np.where(v)[0],np.where(~v)[0];distance=abs(w[a,None]-w[b][None])
  j,k=linear_sum_assignment(distance+100*(distance>.001))
  pairs=np.stack([a[j],b[k]],1)[distance[j,k]<=.001]
  if len(pairs):
   sel=pairs.flatten();ans['pairs']=pairs.tolist()
   ans['matched']={k:table(v[sel],p[sel])for k,p in u.items()}
   ans['width_delta']=float(abs(w[pairs[:,0]]-w[pairs[:,1]]).mean())
   print('match',len(pairs),ans['width_delta'],ans['matched']['gate'],ans['matched']['width'],flush=True)
 save(R/f'challenge_{t}.json',ans)
if __name__=='__main__':
 for u in sys.argv[1:]:run(*u.split('/'))
