"""Closed loop. GPU planner talks to a separate local LIBERO process. No hardware I/O."""
from compile2 import *
from guide import embed,guide,inputs,proposals,apply as align_pos
from decision import match
from encode import encoder
import os,subprocess,tempfile,argparse,hashlib
from scipy.special import softmax
from PIL import Image
S=L/'trials';S.mkdir(exist_ok=True)
class Interpreter:
 def __init__(self,key,net=None):
  self.key=key
  self.m,self.flow,self.adr,self.bank=ready(key)
  self.vocabulary=read(M/f'align_{key}.json')
  self.g=guide(key,self.m)
  self.styles=torch.stack([proposals(self.m,tensors(np.load(M/f'adapt{i}_z.npy'))).mean(0)for i in range(3)])
  self.pca=torch.load('weights/project.pt',weights_only=True,map_location='cuda')
  self.net=encoder() if net is None else net
  self.sha=digest(self.m)
 def resolve(self,word):
  if word not in self.vocabulary['proposals']:raise ValueError('unmatched primitive '+word)
  j=self.vocabulary['terms'].index(word)
  prob=softmax(-np.array(self.vocabulary['cost'])[:,j])
  return prob
 def opcode(self,x,a,word,mode):
  # Compiler gets the anonymous graph selected by the lexical posterior.
  prob=self.resolve(word);code=tensors(self.vocabulary['nodes'])[int(prob.argmax())][None]
  g,p,s=write(self.m,self.flow,self.adr,x,a,code,mode=mode)
  # Observer sees forecast only; option order dynamically permuted.
  order=torch.randperm(len(self.bank),device='cuda')
  c=candidates(self.m,x,a,self.bank[order])
  y,cost,beta=match(c,g,p)
  seq=order.tolist()+[len(c[0])]
  k=seq[int(y)]
  inverse=np.argsort(seq)
  return k,dict(loss=cost[0].cpu().numpy()[inverse].tolist(),amplitude=beta[0].cpu().numpy()[inverse[:2]].tolist(),addresses=s[0].cpu().tolist(),posterior=prob.tolist())
 def observe(self,frames,word,mode='write',adapt=True):
  z=embed(self.net,self.pca,frames)
  x,a=inputs(z)
  if mode=='direct':k=int(self.resolve(word).argmax());record={}
  else:k,record=self.opcode(x,a,word,mode)
  h=proposals(self.m,z)
  style=int((self.styles-h).square().mean((1,2)).argmin())
  shift=align_pos(h-self.g['delta'][style]*float(adapt),self.g)[0].cpu().numpy()
  offset=np.clip(.85*shift,-.033,.033)
  return k,offset,dict(record,mode=mode,option=k,style=style,shift=offset.tolist(),word=word,
     frame_sha=hashlib.sha256(frames.tobytes()).hexdigest())
class Simulator:
 def __init__(self,key):
  self.t=tempfile.TemporaryDirectory(dir='lab/trials');self.root=Path(self.t.name).absolute()
  env=os.environ.copy();env['PYTHONPATH']=str(Path.cwd());env['OPENBLAS_NUM_THREADS']='1'
  self.child=subprocess.Popen(['sim/Scripts/python.exe','-B','lab/runtime.py',str(self.root),key],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',errors='replace')
 def send(self,**kw):
  print(json.dumps(kw),file=self.child.stdin,flush=True)
  for s in self.child.stdout:
   if s.startswith('@@'):return json.loads(s[2:])
  raise RuntimeError('simulator exited')
 def images(self):return np.load(self.root/'input.npy')
 def close(self):
  self.child.stdin.close()
  try:self.child.wait(timeout=12)
  except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
  self.t.cleanup()
PROGRAM=['移放','推合']
@torch.inference_mode()
def trial(engine,sim,pool,i,view,mode,adapt,feedback,program,tag,show):
 sim.send(op='reset',index=i,pool=pool,view=view,show=show)
 records=[]
 for word in program:
  k,offset,r=engine.observe(sim.images(),word,mode,adapt)
  act=sim.send(op='call',option=k,offset=offset.tolist())
  records.append(dict(r,**act))
  # No reward or simulator predicate until the experiment is completely over.
  if feedback and act['width']<.002 and k<len(engine.bank):
   kk,offset2,r2=engine.observe(sim.images(),word,mode,adapt)
   act2=sim.send(op='call',option=kk,offset=np.clip(offset2*.5+offset*.5,-.033,.033).tolist())
   records.append(dict(r2,retry=True,**act2))
 result=sim.send(op='score')
 if show:
  frames=np.load(sim.root/'snaps.npy')
  folder=S/tag;folder.mkdir(exist_ok=True)
  np.savez_compressed(folder/f'{i}.npz',images=frames)
 return dict(key=engine.key,pool=pool,i=i,view=view,mode=mode,adapt=adapt,feedback=feedback,program=program,steps=records,result=result)
@torch.inference_mode()
def suite(key,conditions,seed=1183,net=None):
 torch.manual_seed(seed)
 engine=Interpreter(key,net=net);sim=Simulator(key);t0=time.time()
 try:
  for c in conditions:
   tag=c['tag'];file=S/(tag+'.jsonl')
   d=dict(pool='official',view=0,mode='write',adapt=True,feedback=False,program=PROGRAM,tag=tag)
   d.update({k:v for k,v in c.items()if k in d})
   rows=[] if not file.exists()else [json.loads(s)for s in file.read_text(encoding='utf8').splitlines()if s.strip()]
   for i in c['ids']:
    if any(r['i']==i for r in rows):continue
    row=trial(engine,sim,i=i,show=i in c.get('show',[0,1,2,3,4,5]),**d)
    with file.open('a',encoding='utf8')as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    rows.append(row);print(tag,i,[v['option']for v in row['steps']],row['result']['last'],row['result']['ever'],sum(r['result']['ever']for r in rows),len(rows),round(time.time()-t0,1),flush=True)
   assert digest(engine.m)==engine.sha
 finally:sim.close()
 return engine.net
if __name__=='__main__':
 conf=read(L/'plan'/sys.argv[1])
 net=None
 for key in conf:
  net=suite(key,conf[key],net=net)

