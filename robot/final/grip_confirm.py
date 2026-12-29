from intervene import *
from registry import sha
def check():
 for k,v in read(P/'lock_grip.json').items():assert sha(Path('final')/k)==v,k
def ci(x,group):
 rng=np.random.default_rng(751)
 ids=np.unique(group);a=np.array([x[group==k].mean()for k in ids])
 return np.quantile(rng.choice(a,(5000,len(a))).mean(1),[.025,.975]).tolist()
@torch.inference_mode()
def run(task,split='verify'):
 check();rule=loadrule();m=getnet('tri');assert rule['sha']==digest(m)
 x,ids=traces(task,split);assert len(ids)==160
 raw=collect(m,x[:,:3]);pred=scores(raw,rule)
 pos={k:-v.cpu().numpy() for k,v in pred.items()}
 pos.update(gate05=.5-raw[2][:,-1,91].cpu().numpy(),v1=pred['gate'].cpu().numpy())
 pos['release']=read(M/'orientation_cup.json')['sign']*pos['v1']
 Y=gold(ids,split);ep=np.array([r['ep']for r in Y]);label=np.array([r['held']for r in Y])
 pos['command']=np.ones(len(Y));pos['aperture']=np.array([r['aperture']-.009 for r in Y])
 metrics={k:dict(**table(label,v),interval=ci((v>0)==label,ep))for k,v in pos.items()}
 print(task,'held',int(label.sum()),flush=True)
 for k in ['gate05','mode','aperture']:print(k,metrics[k],flush=True)
 stats=dict(metrics=metrics,ids=ids.tolist(),labels=label.tolist(),pred={k:v.tolist()for k,v in pos.items()},causal={},
  hold_by_attempt=[table(label[j::2],pos['gate05'][j::2])for j in range(2)])
 truth=x[:,3];assert truth.shape==raw[0].shape
 for st,size in [(1,1),(2,8)]:
  res={}
  for mode in ['exchange','remote','rotate','random','same']:
   vals=[];cost=[]
   for z in x.split(12):
    v,q,p=natural(m,z[:,:3],rule,st,size,mode)
    err=(z[:,3]-q).square()-(z[:,3]-p).square()
    cost.append(torch.stack([err.mean((1,2)),err[:,91].mean(1)],1).cpu().numpy());vals.append(v.cpu().numpy())
   u=np.concatenate(vals);error=np.concatenate(cost)
   flip=(u[:,0]>.5)!=(u[:,1]>.5);hold=table(label,.5-u[:,1])
   res[mode]=dict(count=int(flip.sum()),flip_ci=ci(flip,ep),rate=float(flip.mean()),by_truth=[int(flip[label==k].sum())for k in [0,1]],mean_shift=float(abs(u[:,0]-u[:,1]).mean()),after=hold,error_delta=error.mean(0).tolist(),error_ci=ci(error[:,0],ep),address_ci=ci(error[:,1],ep),effects=u.tolist(),err=error.tolist())
  stats['causal'][str(st)+'x'+str(size)]=res
  print(st,size,'flips',[(k,q['count'],round(q['after']['acc'],3)) for k,q in res.items()],flush=True)
 save(R/f'confirm_{task}.json',stats)
if __name__=='__main__':run(*sys.argv[1:])
