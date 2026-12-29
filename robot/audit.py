from train import *
import csv
def ci(x):
 a=np.array(x);rng=np.random.default_rng(713)
 b=a[rng.integers(len(a),size=(4000,len(a)))].mean(1)
 return [float(a.mean()),*np.quantile(b,[.025,.975]).tolist()]
@torch.inference_mode()
def run():
 m=load();sha=digest(m)
 print('frozen',sha,sum(p.numel()for p in m.parameters()),flush=True)
 rows=[];summary={}
 for task in ['bowl','close','combo']:
  ids=range(50)if task=='combo'else range(45,50)
  X,A,I=make([task],ids)
  results=[]
  for x,a in zip(X.split(16),A.split(16)):
   inp=x[:,:3];y=x[:,3]
   def err(q):return (y-q).square().mean((1,2))
   P,V,G,S=m(inp,a)
   z=a.clone();z[:,-1]=0
   rev=a.clone();rev[:,-1,:,:3]*=-1
   sh=a.clone();sh[:,-1]=sh[:,-1].roll(5,0)
   pred=dict(hold=x[:,2],normal=P[:,-1],first=P[:,0],zero_action=m(inp,z)[0][:,-1],
    reverse_action=m(inp,rev)[0][:,-1],shuffle_action=m(inp,sh)[0][:,-1],
    repeat_first=m(inp,a,lambda k,h:V[:,0])[0][:,-1],
    spatial_shift=m(inp,a,lambda k,h:h.roll(53,1))[0][:,-1],
    erase_all=m(inp,a,lambda k,h:0*h)[0][:,-1])
   for t in range(5):
    pred['erase'+str(t+1)]=m(inp,a,lambda k,h:0*h if t==k else h)[0][:,-1]
   assert torch.equal(m(inp,a)[0],P)
   results.append(torch.stack([err(p)for p in pred.values()],1).cpu().numpy())
  mat=np.concatenate(results);print(task,len(X),flush=True)
  for i in ids:
   row=dict(task=task,episode=i,windows=int((I[:,1]==i).sum()))
   row.update({key:float(y) for key,y in zip(pred,mat[I[:,1]==i].mean(0))})
   rows.append(row)
  raw={k:np.array([r[k]for r in rows if r['task']==task])for k in pred}
  summary[task]={k:float(y.mean())for k,y in raw.items()}
  summary[task]['improvement_pct']=ci(100*(1-raw['normal']/raw['hold']))
  summary[task]['shuffle_penalty_pct']=ci(100*(raw['shuffle_action']/raw['normal']-1))
  print(summary[task],flush=True)
 assert sha==digest(m)
 Path('runs/audit.json').write_text(json.dumps(summary,indent=2))
 with open('runs/episodes.csv','w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()

