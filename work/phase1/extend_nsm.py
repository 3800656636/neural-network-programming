"""Continue all NSM weights, with no changes to the old artifacts or to the objective."""
from train import *
root=Path('runs/tree');root.mkdir(exist_ok=True)
def frozen():
 m=load()
 d=torch.load('weights/nsm_extended.pt',weights_only=True,map_location='cuda')
 assert digest(m)==d['parent']
 m.load_state_dict(d['net'])
 assert digest(m)==d['sha']
 return m
def fit(n=2200):
 torch.manual_seed(171)
 m=load();parent=digest(m);X,A,I=make();V,B,_=make(ids=range(40,45))
 m.requires_grad_(True)
 opt=torch.optim.AdamW(m.parameters(),lr=.00012,weight_decay=.01,fused=True)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=n,eta_min=2e-6)
 best=float('inf');log=[];start=time.time()
 for j in range(n+1):
  if j:
   m.train();idx=torch.randint(len(X),(12,),device='cuda');x=X[idx];a=A[idx]
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    p,v,g,s=m(x[:,:3],a)
    err=(p-x[:,3:]).square().mean((2,3))
    loss=err[:,-1].mean()+.25*err[:,:-1].mean()
   loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step();sched.step()
  if j%100==0 or j==n:
   val=valid(m,V,B)
   r=dict(step=j,val=val,time=round(time.time()-start,1),peakMB=torch.cuda.max_memory_allocated()//1000000)
   log.append(r);print(r,flush=True)
   if val<best:
    best=val;torch.save(dict(net=m.state_dict(),sha=digest(m),parent=parent,step=j),'weights/nsm_extended.pt')
   (root/'train.json').write_text(json.dumps(log,indent=2))
 print('chosen',min(log,key=lambda x:x['val']),flush=True)
@torch.inference_mode()
def audit():
 old=load();m=frozen();rows={}
 for task in ('bowl','close','combo'):
  X,A,I=make([task],range(50)if task=='combo'else range(45,50));data=[]
  for x,a in zip(X.split(16),A.split(16)):
   p,v,g,s=m(x[:,:3],a)
   pred=dict(old=old(x[:,:3],a)[0][:,-1],extended=p[:,-1],first=p[:,0],
    erased=m(x[:,:3],a,lambda k,h:h*0)[0][:,-1],early_erased=m(x[:,:3],a,lambda k,h:h*0 if k<4 else h)[0][:,-1])
   data.append(torch.stack([(q-x[:,3]).square().mean((1,2))for q in pred.values()],1).cpu().numpy())
  d=np.concatenate(data)
  e=np.array([d[I[:,1]==i].mean(0)for i in np.unique(I[:,1])],float)
  rows[task]=dict(zip(pred,e.mean(0).tolist()))
  rows[task].update(better=int((e[:,1]<e[:,0]).sum()),n=len(e))
  print(task,rows[task],flush=True)
  np.savetxt(root/f'prediction_{task}.csv',e,delimiter=',',header=','.join(pred),comments='')
 (root/'prediction.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 if 'audit'not in sys.argv:fit()
 audit()
