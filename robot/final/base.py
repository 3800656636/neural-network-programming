from train import *
D=Path('final/data');M=Path('final/model');R=Path('final/record');P=Path('final/plan')
single=('cup','stove','pan') if 'tri' in sys.argv else ('cup','stove')
variant='tri' if 'tri' in sys.argv else 'k3'
def save(path,value):
 path.write_text(json.dumps(value,indent=1,ensure_ascii=False),encoding='utf8')
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def getnet(name='k3'):
 if name=='k4':
  from extend_nsm import frozen
  return frozen()
 s=torch.load(M/(name+'.pt'),map_location='cuda',weights_only=True)
 m=NSM().cuda().eval().requires_grad_(False)
 m.load_state_dict(s['net']);assert s['sha']==digest(m)
 return m
def build(n=3200):
 torch.manual_seed(611);net=NSM().cuda();X,A,I=make(single);V,B,_=make(single,range(40,45))
 base=float((V[:,3]-V[:,2]).square().mean())
 opt=torch.optim.AdamW(net.parameters(),lr=.00042,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00042,total_steps=n,pct_start=.08)
 logs=[];best=float("inf");t=time.time();print(X.shape,V.shape,base,flush=True)
 for j in range(n):
  net.train();idx=torch.randint(len(X),(14,),device='cuda');x=X[idx];a=A[idx]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   pred=net(x[:,:3],a)[0]
   err=(pred-x[:,3:]).square().mean((2,3))
   loss=err[:,-1].mean()+.25*err[:,:-1].mean()
  loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
  if (j+1)%100==0 or j in [0,19,n-1]:
   v=valid(net,V,B)
   rec=dict(n=j+1,validation=v,naive=base,ratio=1-v/base,duration=round(time.time()-t,1))
   logs.append(rec);print(rec,flush=True)
   if v<best:
    best=v;torch.save(dict(net=net.state_dict(),sha=digest(net),cfg=rec),M/(variant+'.pt'))
   save(R/('train_'+variant+'.json'),logs)
 del net,X,A,I,V,B,opt,sched
 torch.cuda.empty_cache();m=getnet(variant)
 x,a,i=make(single,range(45,50))
 with torch.no_grad():
  d=dict(sha=digest(m),parameters=sum(p.numel()for p in m.parameters()),test=valid(m,x,a),copy=float((x[:,2]-x[:,3]).square().mean()),shuffle_action=valid(m,x,a.roll(41,0)),no_action=valid(m,x,a*0))
 print(d,flush=True);save(R/('forecast_'+variant+'.json'),d)
if __name__=='__main__':build(4200 if variant=='tri' else 3200)

