"""Six established anchors -> two unpaired combinations; test real writes.
Four disjoint hold-outs per sensor cover all eight phrases. No ordinal prior.
"""
from pathlib import Path
import os,sys,time,math
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
root=Path(__file__).resolve().parents[2]
out=root/'outputs'/'神经网络编程'/'补充消融'/'anchors'
out.mkdir(exist_ok=True,parents=True)
src=root/'work/early3/series36'
os.chdir(src)
sys.path.insert(0,str(src))
import flow_cycle as Q
from flow_cycle import Bridge,language,torch,F,np,get
import relate as R
torch.set_num_threads(1)
def pair(E,C,seed,flow):
 # Identical architecture, initialization, target rows and update count.
 torch.manual_seed(seed)
 rng=torch.Generator().manual_seed(4510+seed)
 net=Bridge(E.shape[1])
 opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.001)
 y=C.flatten(1).repeat(6,1);feats=E.repeat(6,1)
 for i in range(360):
  t=torch.rand(len(y),1,generator=rng)
  start=.08*torch.randn(len(y),72,generator=rng)
  if not flow:t.zero_();start.zero_()
  pred=net((1-t)*start+t*y,t,feats)
  loss=F.mse_loss(pred,y-start)
  opt.param_groups[0]['lr']=.004*(.1+.9*math.cos(.5*math.pi*i/360)**2)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 return net.eval().requires_grad_(False)
@torch.no_grad()
def infer(net,E,flow):
 n=16 if flow else 1
 x=torch.zeros(len(E),72)
 for k in range(n):x+=net(x,torch.full((len(E),1),k/n),E)/n
 return x.view(-1,3,24)
@torch.no_grad()
def run(net,h,c):
 # The reported quantity is the mean 12-d motion over the same 1024 histories as C4.
 z=h.repeat(len(c),1,1)
 return (net(z,program=c.repeat_interleave(len(h),0))-z[:,1]).reshape(len(c),len(h),12).mean(1).numpy()
def apply(seed):
 z=np.load(f'raw/cycle_{seed}_shared_main.npz')
 words=z['order']
 table=torch.from_numpy(np.load(f'raw/motif_{seed}.npz')['param'])
 E=torch.from_numpy(language(words))
 directions=np.array(['右左上下'.index(x[-1]) for x in words])
 slow=np.array([x[0]=='慢' for x in words])
 net=get(seed)
 obs=Q.events(seed,'held')[:1024,:2]
 outputs=[]
 for fold in range(4):
  hold=((directions==fold)&slow)|((directions==(fold+1)%4)&~slow)
  assert hold.sum()==2
  # No names for held-out prototypes are exposed to fitting or retrieval.
  anchors=table[z['key'][~hold]]
  for rep in range(3):
   runseed=9208+seed+100*rep
   for flow in [False,True]:
    model=pair(E[~hold],anchors,runseed,flow)
    pred=infer(model,E,flow)
    snap=table[torch.cdist(pred.flatten(1),table.flatten(1)).argmin(1)]
    outputs.append((fold,rep,flow,hold,run(net,obs,pred),run(net,obs,snap)))
 np.savez_compressed(out/f'predictions_{seed}.npz',words=words,fold=[v[0]for v in outputs],rep=[v[1]for v in outputs],flow=[v[2]for v in outputs],hold=[v[3]for v in outputs],direct=[v[4]for v in outputs],snap=[v[5]for v in outputs])
def score():
 rows=[]
 for s in R.seeds:
  f=np.load(out/f'predictions_{s}.npz')
  voc=np.load(f'data/judge_stories_{s}.npz')['vocabulary'];v=np.load(f'data/vault_{s}.npz')
  assert np.array_equal(voc[np.argsort(voc)],f['words'])
  desired=v['movement'][np.argsort(voc)]@v['axes']
  for j in range(len(f['rep'])):
   for kind in ('direct','snap'):
    dist=np.linalg.norm(f[kind][j,:,None]-desired[None],axis=2)
    for k in range(8):
     rows.append(dict(seed=s,fold=f['fold'][j],rep=f['rep'][j],kind=kind,method='flow' if f['flow'][j] else 'regression',group='unseen' if f['hold'][j,k] else 'seen',word=f['words'][k],correct=int(dist[k].argmin()==k),strict=int(dist[k,k]<=.1),error=dist[k,k]))
 R.dump(out/'all.csv',rows)
 summary=R.agg(rows,['method','group','kind'],['correct','strict','error'])
 R.dump(out/'summary.csv',summary)
 for r in summary:print(*r.values())
if __name__=='__main__':
 t=time.time()
 for s in R.seeds:
  apply(s)
  print(s,round(time.time()-t,2),flush=True)
 score()
