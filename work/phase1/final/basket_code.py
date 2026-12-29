"""Transfer the frozen five-round kitchen model to the living-room primitive vocabulary.
A deployment command is resolved from the model forecast alone, using the same matching procedure.
"""
import basket_data as ds
from basket_files import BD,BK
from wordflow import getnet,probe,write,choose,apply,fetch,Address,SkillFlow,match,candidates,repeat,M,R,digest,save,read,torch,nn,tensors
from guide import inputs,embed
from encode import encoder
import numpy as np,h5py,time,sys
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from families import best
def graph_t(nodes):
 # Causal order identifies the eight rows. Pairwise distances + signed displacements.
 p=nodes[:,[0,4,7,10,12,15,18,21],:3]
 d=p[:,None]-p[:,:,None]
 return np.linalg.norm(d,axis=-1)+d[...,0]-.5*d[...,1]+d[...,2]*.5
def library():
 trajectories=[];probes=[];names=[];mapped=[]
 for k in BK:
  codes=[];paths=[];goals=[]
  for i in range(40):
   h,a=ds.get(k,i);ix=ds.waypoint(h)
   paths.append(h[ix,:7])
   ii=ix.clip(0,len(a)-4)
   codes.append(a[ii[:,None]+np.arange(4)])
   goals.append(h[ds.event(h)[1],:3])
  trajectories.append(ds.median(np.stack(paths)))
  probes.append(np.median(np.stack(codes),0))
  mapped.append(np.array(goals))
 y=np.stack(trajectories);u=np.stack(probes)
 # Choose phases on the basis of separation in the single-skill action traces only.
 idx=[]
 for a,b in [(1,6),(6,11),(12,20)]:
  div=[]
  for j in range(a,b):
   D=cdist(u[:,j].reshape(len(u),-1),u[:,j].reshape(len(u),-1))
   div.append(D[np.triu_indices(4,1)].min())
  idx.append(a+int(np.argmax(div)))
 vocab=graph_t(y)
 f=vocab.reshape(len(BK),-1);cost=cdist(f,f)
 print('phases',idx,'command distances',cost.round(2),flush=True)
 out=dict(vocab=vocab.tolist(),phase=idx,paths=y.tolist(),poses=np.stack(mapped).tolist(),basis=u[:,idx].tolist(),words=ds.words)
 save(M/'basket_templates.json',out)
 return out
def anchors(h):
 b,g,e=ds.event(h)
 return np.array([1,b//2,b-3,g,(e+g)//2,e-3,min(e+5,len(h)-1)]).clip(1,len(h)-1)
@torch.inference_mode()
def encode_data():
 # Each of 7 tubes is a causal two-frame window. The translator is trained on static histories
 # (these appear also in the original kitchen translator). No second placement or complete demo exists.
 net=encoder()
 pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 t=time.time()
 for key in BK:
  dest=BD/f'{key}_image.npz'
  if dest.exists():continue
  X=[]
  with h5py.File(BD/(key+'.hdf5'))as f:
   for i in range(50):
    h,u=ds.get(key,i);p=anchors(h)
    q=f[f'data/demo_{i}/obs/agentview_rgb'][:]
    x=q[np.stack((p-1,p),1)][:,:,::-1]
    from encode import batch
    from prepare import project
    X.append(project(batch(net,x).half().float(),pca).half().cpu().numpy())
  x=np.stack(X)
  assert np.isfinite(x).all() and x.shape==(50,7,144,128)
  tmp=dest.with_suffix('.temp.npz');np.savez(tmp,x=x);tmp.replace(dest)
  print('images',key,round(time.time()-t,2),flush=True)
def stream(ids):
 items=[]
 for k in BK:
  with np.load(BD/(k+'_image.npz'))as f:items.append(f['x'][ids])
 return tensors(np.concatenate(items,axis=0))
def data(ids):
 z=stream(ids).flatten(0,1)
 u=z[:,None].expand(-1,3,-1,-1)
 return inputs(u)
@torch.inference_mode()
def grouping():
 # Diagnostic only. Names applied by one optimal permutation on the training assignments.
 m=getnet('tri')
 x=stream(slice(None));g=[]
 torch.manual_seed(5041);proj=torch.randn(256,16,device='cuda')/16.
 for p in x.flatten(0,1).split(12):
  v=m(*inputs(p[:,None].expand(-1,3,-1,-1)))[1]
  g.append((v.mean(1)@proj).cpu().numpy())
 s=np.concatenate(g).reshape(len(x),7,-1)
 s=(s[:,1:]-s[:,:1]).reshape(len(x),-1).astype(np.float64)
 mask=np.arange(len(s))%50<40
 y=np.arange(len(s))//50
 s-=s[mask].mean(0)
 gram=s[mask]@s[mask].T
 e,vec=np.linalg.eigh(gram)
 rank=max(3,int((e>e.mean()).sum()))
 a=s@s[mask].T@(vec[:,-rank:]/np.sqrt(e[-rank:].clip(1.e-8)))
 ix=np.random.default_rng(1726).permutation(np.where(mask)[0])
 center,_=best(a[ix],4);j=cdist(a,center).argmin(1)
 table=np.zeros((4,4),int);np.add.at(table,(j[mask],y[mask]),1)
 _,p=linear_sum_assignment(-table);pred=p[j]
 out=dict(mapping=p.tolist(),rank=rank,groups=j.tolist(),confusion=table.tolist(),assigned=pred.tolist())
 for name,test in [('train',mask),('valid',(~mask)&(np.arange(200)%50<45)),('audit',np.arange(200)%50>=45)]:
  out[name]=int(sum(pred[test]==y[test]))
 save(R/'basket_cluster.json',out)
 print('descriptive clustering',[out[q]for q in ['train','valid','audit']],flush=True)
def roles():
 d=read(M/'basket_templates.json')
 return tensors(np.array(d['vocab'])),tensors(np.array(d['basis']))
def fit(n=2450):
 torch.manual_seed(96802);m=getnet('tri');finger=digest(m);library()
 vocab,t=roles();K=4
 X,A=data(slice(0,40))
 ids,U,_,phase,P0,H,T,V,S=probe(m,X,A,t,n=864)
 ad=Address().cuda();opt=torch.optim.AdamW(ad.parameters(),lr=.0017,fused=True)
 y=(.0001+S).log();y-=y.mean(1,keepdim=True)
 for i in range(500):
  k=torch.randint(len(y),(24,),device='cuda')
  loss=(ad(H[k].float())-y[k]).square().mean()
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 ad.eval().requires_grad_(False)
 sel=torch.cat([ad(f.float()).topk(32).indices for f in H.split(24)])
 energy=float(S.gather(1,sel).sum()/S.sum())
 w=SkillFlow(torch.zeros(1,device='cuda')).cuda()
 opt=torch.optim.AdamW(w.parameters(),lr=.00065,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00065,total_steps=n,pct_start=.1)
 t0=time.time();log=[]
 for step in range(n):
  l=24 if step<700 else 12
  i=torch.randint(len(y),(l,),device='cuda')
  code=torch.randint(K,(l,),device='cuda');k=phase[i];tag=vocab[code];sites=sel[i]
  h=fetch(H[i,:,-256:].float(),sites);target=fetch(V[i,code].float(),sites)-h
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   t1=torch.rand((l,1,1),device='cuda')
   v=w.velocity(h,t1*target,tag,k,t1).float()
   fm=(v-target).square().mean()/target.square().mean().clamp_min(1.e-7)
   loss=fm
   if step>=700:
    delta=w.solve(h,tag,k,2)
    pred=apply(m,X[ids[i]],U[i],sites,delta).float()
    q=T[i,code].float();p=P0[i].float();q2=T[i,(code+1+step%3)%K].float()
    ms=lambda a,b:(a-b).square().mean((1,2))
    den=ms(p,q).clamp_min(2.e-5)
    margin=(ms(pred,q)-torch.minimum(ms(pred,q2),ms(pred,p)))/den
    loss=(ms(pred,q)/den).mean()+.15*fm+.6*(.29+margin).relu().mean()
  loss.backward();nn.utils.clip_grad_norm_(w.parameters(),1.);opt.step();sched.step()
  if step%300==0 or step==n-1:
   r=dict(step=step,loss=float(loss.detach()),flow=float(fm.detach()),seconds=time.time()-t0);log.append(r);print(r,flush=True)
 assert digest(m)==finger
 torch.save(dict(sha=finger,adr=ad.state_dict(),flow=w.state_dict()),M/'basket_writer.pt')
 save(R/'basket_fit.json',dict(energy=energy,steps=log))
def loadmodel():
 m=getnet('tri');q=torch.load(M/'basket_writer.pt',weights_only=True,map_location='cuda')
 assert q['sha']==digest(m)
 w=SkillFlow(q['flow']['rank']).cuda().eval().requires_grad_(False);w.load_state_dict(q['flow'])
 ad=Address().cuda().eval().requires_grad_(False);ad.load_state_dict(q['adr'])
 return m,w,ad,*roles()
@torch.inference_mode()
def audit():
 m,w,ad,vocab,t=loadmodel()
 X,A=data(slice(40,45))
 stats={}
 for hist,a in zip(X.split(3),A.split(3)):
  d=repeat(candidates(m,hist,a,t),4)
  x=repeat(hist,4);u=repeat(a,4);tag=vocab.repeat(len(hist),1,1)
  for name in ['write','wrong','scramble','off']:
   out,rest,sites=write(m,w,ad,x,u,tag,mode=name)
   k=match(d,out,rest)[0]
   stats.setdefault(name,[]).extend(k.tolist())
 q={k:dict(correct=sum(j==i%4 for i,j in enumerate(v)),idle=v.count(4),n=len(v))for k,v in stats.items()}
 print('single-word',q,flush=True);save(R/'basket_decode.json',q)
if __name__=='__main__':
 for f in sys.argv[1:]:
  {'encode':encode_data,'fit':fit,'check':audit,'cluster':grouping}[f]()
