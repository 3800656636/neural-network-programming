"""Evaluation-only. No routine in the functioning policy imports this module."""
from holding import *
from scipy.stats import rankdata
def auc(y,v):
 a=rankdata(v)
 den=y.sum()*(len(y)-y.sum())
 return float((a[y].sum()-y.sum()*(y.sum()+1)/2)/den)if den>0 else None
def table(y,v):
 y=np.array(y).astype(bool);p=np.array(v)>0
 return dict(TP=int((p&y).sum()),FN=int((~p&y).sum()),FP=int((p&~y).sum()),TN=int((~p&~y).sum()),acc=float((p==y).mean()),auc=auc(y,v),bal=float(.5*(p[y].mean()+(~p[~y]).mean()))if y.any()and (~y).any()else None)
def gold(ids,split):
 return [read(R/f'protected/{split}/{i}.json')for i in ids]
@torch.inference_mode()
def audit(name,split):
 rule=loadrule();m=getnet('tri');assert rule['sha']==digest(m)
 x,ids=traces(name,split);o=collect(m,x[:,:3]);v=scores(o,rule);a=scores(collect(m,x[:,4:]),rule)
 records=gold(ids,split)
 y=np.array([r['held'] for r in records])
 pred={k:b.cpu().numpy()for k,b in v.items()}
 pred['gate_half']=o[2][:,-1,91].cpu().numpy()-.5
 pred['command_only']=np.ones(len(v['gate']))
 pred['aperture_oracle']=np.array([r['aperture']-.009 for r in records])
 metrics={k:table(y,q)for k,q in pred.items()}
 print(name,split,len(y),int(y.sum()),'lifted',sum(r['height']>.045 for r in records),'bilateral',sum(r['bilateral']>=.8 for r in records),flush=True)
 for k in ['mode','gate','gate_half','slot','aperture_oracle']:print(k,metrics[k],flush=True)
 out=dict(metrics=metrics,ids=ids.tolist(),labels=y.tolist(),pred={k:b.tolist()for k,b in pred.items()},release={k:b.tolist()for k,b in a.items()})
 save(R/f'grade_{name}_{split}.json',out)
if __name__=='__main__':
 for a in sys.argv[1:]:audit(*a.split('/'))
