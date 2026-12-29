"""Human program over unpaired motor roles. Feedback in the forecast space.
No optimizer, task instance, object coordinates, reward or demonstration index at inference.
"""
from session import *
import re
def parse(line):
 cmds=[]
 for s in line.replace('；',';').replace(' ','').split(';'):
  item=re.fullmatch(r'([^\[\]]+)(?:\[\+([0-9.]+)×([^\[\]]+)\])?',s)
  if item is None:raise ValueError(s)
  word,ratio,aux=item.groups();ratio=float(ratio or '0')
  if not 0<=ratio<=.45:raise ValueError('outside calibrated blend range')
  cmds.append((word,ratio,aux))
 return cmds
def projected(mixed,left,right):
 u=right-left
 d=u.square().sum()
 return ((mixed-left)*u).sum()/d.clamp_min(1.e-10)
def bind(interp,x,a,words,alpha,mode,adjust=True):
 # Operation 1. Write endpoints and a mixture. No actuator coordinates, word IDs or mixing parameter pass the forecast boundary.
 m,w,ad=interp.m,interp.flow,interp.adr
 graph=tensors(interp.vocabulary['nodes'])
 cond=torch.stack([graph[int(interp.resolve(s).argmax())]for s in words])
 p,v=centered(m,x,a);s=choose(v,ad);k=len(PHASE)
 base=repeat(fetch(v[:,-1],s),2*k)
 edits=w.solve(base,repeat(cond,k),torch.arange(k,device=x.device).repeat(2),3).reshape(2,k,32,256)
 addr=repeat(s,k)
 if mode=='off':edits.zero_()
 if mode=='wrong':addr=(addr+53)%144
 if mode=='swap':edits=edits.flip(0)
 if mode=='scramble':edits=edits.roll(12,2)
 def evaluate(delta):
  return apply(m,repeat(x,k),repeat(a,k),addr,delta)
 left=evaluate(edits[0]);right=evaluate(edits[1])
 def interpolate(t):
  g=evaluate(edits[0]+t*(edits[1]-edits[0]))
  return g,float(projected(g,left,right))
 t=alpha;mixed,y=interpolate(t);raw=y
 lo=0.;hi=1.
 # Bisection through the frozen model. This is numerical feedback, not ground-truth task feedback.
 if adjust and alpha>0 and (right-left).square().mean().item()>1.e-9:
  for _ in range(8):
   if abs(y-alpha)<.003:break
   if y>alpha:hi=t
   else:lo=t
   t=(hi+lo)/2
   mixed,y=interpolate(t)
 if mode=='cutmix':mixed=left
 return (left,right,mixed,p),dict(before=raw,iteration_gain=t,addresses=s[0].cpu().tolist())
def decode(interp,x,a,forecasts):
 # Operation 2. Blind decoder. Its inputs do not include words, command weights, or target option IDs.
 left,right,mixed,p=forecasts
 order=torch.randperm(len(interp.bank),device='cuda')
 c=candidates(interp.m,x,a,interp.bank[order])
 r,cost,beta=match(c.repeat(2,1,1,1,1),torch.stack([left,right]),p.repeat(2,1,1))
 ids=order.tolist()+[len(order)]
 k,j=[ids[q]for q in r.tolist()]
 strength=float(projected(mixed,left,right).clamp(0,.45))
 if j==len(order)or k==j:strength=0.
 return k,j,strength,cost[:,np.argsort(ids)].cpu().tolist()
def program_step(interp,frames,cmd,mode,adapt,adjust):
 word,amount,aux=cmd
 if aux is None:
  k,v,log=interp.observe(frames,word,mode if mode!='cutmix'else 'write',adapt)
  if mode=='swap':k=(1-k)if k<2 else k
  return dict(option=k,offset=v.tolist(),ratio=0.,aux=2),log
 z=embed(interp.net,interp.pca,frames);x,a=inputs(z)
 if mode=='direct':
  k=int(interp.resolve(word).argmax());j=int(interp.resolve(aux).argmax())
  gain=amount;cost=[];diag={}
 else:
  forecasts,diag=bind(interp,x,a,[word,aux],amount,mode,adjust)
  k,j,gain,cost=decode(interp,x,a,forecasts)
 h=proposals(interp.m,z)
 style=int((interp.styles-h).square().mean((1,2)).argmin())
 offset=np.clip(.85*align_pos(h-interp.g['delta'][style]*float(adapt),interp.g)[0].cpu().numpy(),-.033,.033)
 diag.update(dict(mode=mode,option=k,aux=j,style=style,shift=offset.tolist(),word=word,requested=amount,ratio=gain,loss=cost,frame_sha=hashlib.sha256(frames.tobytes()).hexdigest()))
 return dict(option=k,offset=offset.tolist(),ratio=gain,aux=j),diag
class Rig(Simulator):
 def __init__(self,key):
  self.t=tempfile.TemporaryDirectory(dir='lab/trials');self.root=Path(self.t.name).absolute()
  env=os.environ.copy();env['PYTHONPATH']=str(Path.cwd());env['OPENBLAS_NUM_THREADS']='1'
  self.child=subprocess.Popen(['sim/Scripts/python.exe','-B','lab/runtime_mix.py',str(self.root),key],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',errors='replace')
def run_episode(engine,sim,i,case):
 tag=case['tag'];line=case.get('program','移放[+0.21×推合];推合');view=case.get('view',0)
 mode=case.get('mode','write');adapt=case.get('adapt',True)
 show=i in case.get('show',[0,1,2,3,4,5,50,51,52,53,54,55])
 sim.send(op='reset',index=i,pool=case.get('pool','official'),view=view,show=show)
 trace=[]
 for cmd in parse(line):
  call,rec=program_step(engine,sim.images(),cmd,mode,adapt,case.get('adjust',True))
  act=sim.send(op='call',**call)
  trace.append(dict(rec,**act))
 result=sim.send(op='score')
 if show:
  frames=np.load(sim.root/'snaps.npy')
  folder=S/tag;folder.mkdir(exist_ok=True)
  np.savez_compressed(folder/f'{i}.npz',images=frames)
 return dict(key=engine.key,i=i,mode=mode,view=view,adapt=adapt,program=line,steps=trace,result=result)
@torch.inference_mode()
def run(conf):
 net=None;torch.manual_seed(711)
 for key,cases in conf.items():
  engine=Interpreter(key,net=net);net=engine.net;sim=Rig(key);tt=time.time()
  try:
   for case in cases:
    tag=case['tag'];f=S/(tag+'.jsonl')
    rows=[]if not f.exists()else [json.loads(s)for s in f.read_text(encoding='utf8').splitlines()if s.strip()]
    for i in case['ids']:
     if any(r['i']==i for r in rows):continue
     d=run_episode(engine,sim,i,case)
     with f.open('a',encoding='utf8')as z:z.write(json.dumps(d,ensure_ascii=False)+'\n')
     rows.append(d)
     print(tag,i,[r['option']for r in d['steps']],d['result']['last'],d['result']['ever'],sum(r['result']['ever']for r in rows),len(rows),round(time.time()-tt,1),flush=True)
    assert digest(engine.m)==engine.sha
  finally:sim.close()
  del engine
if __name__=='__main__':run(read(L/'plan'/sys.argv[1]))
