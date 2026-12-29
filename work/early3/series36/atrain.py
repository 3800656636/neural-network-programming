from ring import *
first=['full','dual','transformer','state','competition','cnn','gru','mlp','hierarchy','noForce','noProgram','onlyProduct','noGate','noAddress','noHistory','once','shared','passive','noise','conflict','missing','bi','replace','add','oneSlot','slot4fair','noSkip','sharedNoComp','separate']
def dataset(seed,name,n):
 st=states(n,21000+seed);q=commands(n,22000+seed)[0]
 g=cg(69212+seed)
 if name=='passive':q[:,1]=0
 x,c=encode(*st,q);ans=world(*st,q);mask=st[0]==q[:,:1]
 if name=='noise':
  j=torch.rand(n,generator=g)<.5;c[j]=c[torch.randperm(n,generator=g)][j]
 if name=='missing':c[torch.rand(n,generator=g)<.5]=0
 if name=='conflict':
  # Exact duplicates carry two incompatible goals; conflict resolution is intentionally underdetermined.
  half=n//2
  alt=q[:half].clone();alt[:,1]=(alt[:,1]+2)%4
  x[half:]=x[:half];c[half:]=c[:half];mask[half:]=mask[:half];ans[half:]=world(*(u[:half]for u in st),alt)
 return x,c,ans,mask
def mpath(tag,name,s,j=0):return f'models/{tag}/{name}_{s}'+(f'_{j}' if j else '')+'.pt'
def getnet(name,s,tag='ring',j=0):
 a=build(name);a.load_state_dict(torch.load(mpath(tag,name,s,j),weights_only=True,map_location='cpu'));return a.eval().requires_grad_(False)
@torch.inference_mode()
def predict(net,x,c,bs=512):
 return torch.cat([net(xx,cc).argmax(2)for xx,cc in zip(x.split(bs),c.split(bs))])
@torch.inference_mode()
def evaluate(net,seed,n=2048,L=16):
 st=states(n,seed);pr=st
 qs=commands(n,seed+1,L);masks=[]
 res={}
 for op in range(4):
  q=qs[0].clone();q[:,1]=op
  x,c=encode(*st,q)
  ref=world(*st,q);mask=st[0]==q[:,:1];y=predict(net,x,c)
  res[f'op{op}']=torch.stack([(y==ref)[mask],((y==ref)|mask).all(1),(y==ref).all(1)],1)
  if op>0:
   passive=q.clone();passive[:,1]=0;passive=world(*st,passive)
   res[f'op{op}_diff']=((passive!=ref)&mask).any(1)
 mode=qs[0].clone();mode[:,1]=1
 same=st
 res['repeats']=[]
 for j,q in enumerate(qs):
  # Free-running, with actions as interface, every subsequent position is the model's own.
  x,c=encode(*pr,q);out=predict(net,x,c);ref=world(*st,q)
  which=st[0]==q[:,:1];masks.append(torch.stack([(out==ref)[which],((out==ref)|which).all(1),(out==ref).all(1)],1))
  pr=(pr[0],pr[2],out);st=(st[0],st[2],ref)
 res['trace']=torch.stack(masks)
 del res['repeats']
 return res
def fit(name,seed,tag,steps,bs=192,n=32768,device='cpu'):
 dest=Path('raw')/tag;dest.mkdir(exist_ok=True)
 (Path('models')/tag).mkdir(exist_ok=True)
 leaf=dest/f'{name}_{seed}'
 if leaf.with_suffix('.json').exists():return
 t=time.time();torch.manual_seed(seed)
 net=build(name);x,c,y,mask=dataset(seed,name,n);m=1+mask.float()*2
 x,c,y,m=[v.to(device) for v in (x,c,y,m)];net=net.to(device)
 log=[];chk=[j for j in (32,128,512,1024,2048) if j<steps]+[steps]
 lr=.0035*(min(1,48/getattr(net,'d',32)))**.9
 def loss(ii):
  yy=net(x[ii],c[ii])
  return (F.cross_entropy(yy.flatten(0,1),y[ii].flatten(),reduction='none').view(-1,4)*m[ii]).mean()/1.5
 @torch.no_grad()
 def record(j,l):
  log.append((j,float(l)))
  if name in ['full','state','dual','competition','hierarchy'] and j<steps:
   torch.save(net.state_dict(),mpath(tag,name,seed,j))
 if device=='cuda':
  graphlearn(net,loss,steps,bs,n,5500+seed,lr=lr,checkpoints=chk,cb=record)
 else:
  opt=torch.optim.AdamW(net.parameters(),weight_decay=.001,betas=(.9,.985))
  order=torch.randint(n,(steps,bs),generator=cg(5500+seed))
  for i,ii in enumerate(order):
   opt.zero_grad(set_to_none=True)
   opt.param_groups[0]['lr']=lr*min(1.,.15+.85*i/60)*(.08+.92*.5*(1+math.cos(math.pi*max(0,(i/(steps-1)-.1)/.9))))
   v=loss(ii);v.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
   if i+1 in chk:record(i+1,v)
 secs=time.time()-t
 net=net.cpu().eval().requires_grad_(False)
 torch.save(net.state_dict(),mpath(tag,name,seed))
 res=evaluate(net,485513 if tag=='ring' else 488041,2048 if tag=='ring' else 1024)
 atomicnp(leaf.with_suffix('.npz'),**res)
 p=npar(net)
 jdump(leaf.with_suffix('.json'),dict(net=name,seed=seed,tag=tag,device=device,steps=steps,n=n,bs=bs,lr=lr,trainsec=secs,loss=log,params=p,sha=digest(net)))
 print(tag,name,seed,p,round(secs,2),np.round(np.array(log)[:,1],4),'one',np.round([float(res[f'op{op}'][:,2].float().mean()) for op in range(4)],4),'eight',round(float(res['trace'][:8,:,2].all(0).float().mean()),4),flush=True)
def run(tag='ring',steps=2400,subset=first,seeds=S,device='cpu'):
 for s in seeds:
  for name in subset:
   fit(name,s,tag,steps,device=device)
   if device=='cuda':gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 if sys.argv[1]=='pilot':run('pilotA',2000,['full','dual','transformer','cnn','noGate','competition'],[4401])
 elif sys.argv[1]=='main':run(steps=int(sys.argv[2]))
 elif sys.argv[1]=='extra':run(steps=int(sys.argv[2]),subset=[v for v in conf()if v not in first],device=sys.argv[3])
