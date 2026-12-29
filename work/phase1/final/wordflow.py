"""Three-role flow compiler. Uses native proposal and forecast targets, no compositional traces."""
from base import *
from bank import SkillFlow,acts,repeat,fetch,centered,apply,candidates
from compile2 import Address,feats,choose,write
from decision import match
from guide import inputs
def roles():
 return tensors(read(M/'family.json')['nodes']),tensors(np.load(M/'probes.npy'))
@torch.no_grad()
def probe(m,X,A,t,n=864):
 cat=[];K=len(t)
 for j in range(n//8):
  ii=torch.randint(len(X),(8,),device='cuda');x=X[ii,:3];a=A[ii]
  if j%3!=2:
   x=x[:,-1:].expand(-1,3,-1,-1);a[:,:2]=0;a[:,:2,:,6]=-1
  k=torch.randint(3,(len(x),),device='cuda')
  p,h=centered(m,x,a)
  q,v,*_=m(repeat(x,K),acts(repeat(a,K),t[:,k].transpose(0,1).flatten(0,1)))
  q=q[:,-1].reshape(len(x),K,144,128);v=v[:,-1].reshape(len(x),K,144,256)
  score=(q-p[:,None]).square().mean((1,3))
  cat.append([ii,a,torch.full_like(ii,int(j%3!=2)),k,p.half(),feats(h).half(),q.half(),v.half(),score])
 return [torch.cat(z)for z in zip(*cat)]
def loadflow():
 m=getnet('tri');ck=torch.load(M/'writer.pt',map_location='cuda',weights_only=True)
 assert digest(m)==ck['sha']
 w=SkillFlow(ck['flow']['rank']).cuda().eval().requires_grad_(False);w.load_state_dict(ck['flow'])
 adr=Address().cuda().eval().requires_grad_(False);adr.load_state_dict(ck['adr'])
 vocab,t=roles();return m,w,adr,vocab,t
def fit(nsteps=2450):
 torch.manual_seed(904);m=getnet('tri');sha=digest(m);vocab,t=roles();K=len(vocab)
 X,A,_=make(('cup','pan','stove'))
 ids,U,static,phase,P0,H,T,V,S=probe(m,X,A,t)
 ad=Address().cuda();opt=torch.optim.AdamW(ad.parameters(),lr=.0017,fused=True)
 y=(.0001+S).log();y=y-y.mean(1,keepdim=True)
 for j in range(500):
  i=torch.randint(len(y),(24,),device='cuda')
  loss=(ad(H[i].float())-y[i]).square().mean()
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 ad.eval().requires_grad_(False)
 sel=torch.cat([ad(f.float()).topk(32).indices for f in H.split(24)])
 energy=float(S.gather(1,sel).sum()/S.sum());print('retained',energy,flush=True)
 w=SkillFlow(torch.zeros(1,device='cuda')).cuda();opt=torch.optim.AdamW(w.parameters(),lr=.00065,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00065,total_steps=nsteps,pct_start=.1)
 t0=time.time();logs=[]
 for j in range(nsteps):
  i=torch.randint(len(y),(24 if j<700 else 12,),device='cuda')
  code=torch.randint(K,(len(i),),device='cuda');k=phase[i];tag=vocab[code];sites=sel[i]
  h=fetch(H[i,:,-256:].float(),sites);target=fetch(V[i,code].float(),sites)-h
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   t1=torch.rand((len(i),1,1),device='cuda')
   v=w.velocity(h,t1*target,tag,k,t1).float()
   fm=(v-target).square().mean()/target.square().mean().clamp_min(1.e-7)
   loss=fm
   if j>=700:
    delta=w.solve(h,tag,k,2)
    x=X[ids[i],:3];x=torch.where(static[i,None,None,None].bool(),x[:,-1:],x)
    pred=apply(m,x,U[i],sites,delta).float()
    q=T[i,code].float();p=P0[i].float();q2=T[i,(code+1+j%2)%K].float()
    ms=lambda a,b:(a-b).square().mean((1,2))
    den=ms(p,q).clamp_min(2.e-5)
    margin=(ms(pred,q)-torch.minimum(ms(pred,q2),ms(pred,p)))/den
    loss=(ms(pred,q)/den).mean()+.15*fm+.6*(.29+margin).relu().mean()
  loss.backward();nn.utils.clip_grad_norm_(w.parameters(),1.);opt.step();sched.step()
  if j%200==0 or j==nsteps-1:
   r=dict(step=j,loss=float(loss.detach()),flow=float(fm.detach()),elapsed=round(time.time()-t0,1));logs.append(r);print(r,flush=True)
 assert digest(m)==sha
 torch.save(dict(sha=sha,adr=ad.state_dict(),flow=w.state_dict()),M/'writer.pt')
 save(R/'writer.json',dict(energy=energy,logs=logs))
@torch.inference_mode()
def evaluate():
 m,w,adr,vocab,t=loadflow();X,A,_=make(('cup','pan','stove'),range(40,45))
 out={}
 for x,a in zip(X.split(4),A.split(4)):
  x=x[:,:3];K=len(t);C=repeat(candidates(m,x,a,t),K)
  for mode in ('write','wrong','off','scramble','random'):
   g,p,s=write(m,w,adr,repeat(x,K),repeat(a,K),vocab.repeat(len(x),1,1),mode=mode)
   idx,_,_=match(C,g,p)
   out.setdefault(mode,[]).append(idx.reshape(-1,K).cpu().numpy())
 ans={}
 for mode,o in out.items():
  v=np.concatenate(o);ans[mode]=dict(calls=v.size,correct=int((v==np.arange(K)).sum()),abstain=int((v==K).sum()))
 print(ans,flush=True);save(R/'decode_dev.json',ans)
if __name__=='__main__':
 if 'check' not in sys.argv:fit()
 evaluate()
