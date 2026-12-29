from judge_relate import *
def laws(s):
 # Independent reproduction of the two generators for integration only.
 r=np.random.default_rng(610910+s)
 def draw():
  a=r.gamma(.55,1,(16,8,8))+.004
  for i in range(120):
   a/=a.sum(2,keepdims=True);a/=a.sum(1,keepdims=True)
  return a
 return draw(),draw()
def run():
 rows=[]
 for s in seeds:
  _,code,acc=labels(s);assert acc==1.
  vocab=np.load(f'data/judge_stories_{s}.npz')['vocabulary']
  index=code[np.argsort(np.argsort(vocab))]
  expected=np.load(f'data/vault_{s}.npz')
  truth=expected['movement']@expected['axes']
  estimates=np.load(f'raw/motif_{s}.npz')['effect'][index]
  program=np.load(f'models/lesson_{s}.npz')
  before,after=laws(s)
  for mode,world in [('existing',before),('changed',after)]:
   def judge(N,name,p):
    pred=p@estimates
    # Conditional expected increment. Sensor noise in the future frame is independent and contributes a common constant.
    loss=np.square(pred[:,:,None,:]-truth[None,None,:,:]).sum(3)
    mse=(world*loss).sum((1,2))/8
    ce=-(world*np.log(p)).sum((1,2))/8
    acc=np.take_along_axis(world,p.argmax(2)[...,None],2).mean((1,2))
    for j in range(len(world)):
     rows.append(dict(phase=mode,seed=s,law=j,n=N,method=name,ce=ce[j],mse=mse[j],top=acc[j]))
   judge(0,'oracle',world)
   for k in program.files:
    size,name=k.split('_');N=int(size)
    if mode=='existing' and name not in ['flat','local','text','unrelated','checked','checkedOther','pool']:continue
    if mode=='changed' and (N!=512 or name not in ['flat','old','shuffled','misname'] and not name.startswith('lesson')):continue
    judge(N,name,program[k][:,index][:,:,index])
 dump('summary/C_knowledge_world.csv',rows)
 out=agg(rows,['phase','n','method'],['ce','mse','top'])
 dump('summary/C_knowledge.csv',out)
 for r in out:
  if r['n'] in [128,512,0]or r['method']=='pool':print(r['phase'],r['n'],r['method'],np.round([r[k]for k in ['ce','mse','top']],4))
 # Matched difference, resample sensor model first then its 16 independent laws.
 def get(phase,N,k):
  return np.array([r['ce']for r in rows if r['phase']==phase and r['method']==k and r['n']==N]).reshape(8,16)
 r=np.random.default_rng(853746);delta=[]
 for phase,N,a,b in [('existing',n,'local','pool')for n in [32,128,512,2048]]+[('changed',512,'flat','lesson8192'),('changed',512,'old','lesson8192')]:
  diff=get(phase,N,a)-get(phase,N,b)
  bs=diff[r.integers(8,size=(5000,8,1)),r.integers(16,size=(5000,8,16))].mean((1,2))
  lo,hi=np.quantile(bs,[.025,.975])
  delta.append(dict(phase=phase,n=N,reference=a,new=b,gain=diff.mean(),lo=lo,hi=hi,wins=(diff>0).sum(),sensorWins=(diff.mean(1)>0).sum()))
 dump('summary/C_knowledge_gain.csv',delta)
if __name__=='__main__':run()
