from taptour import *
from pace import Pacer
class Interface(Machine):
 def __init__(self,m,s,where):
  super().__init__(m,4096,s);self.blank=where;self.pace=Pacer();self.num=0
 def forward(self,st,k=None,replay=None):
  q=self.q.clone()
  if k is None and self.blank>=0:q[:,0]=self.blank
  if k is not None:q[:,1]=self.order[k]
  x,c=encode(*st,q);x=x.cuda();c=c.cuda()
  if replay is None:
   y,p,h=self.net(x,c,trace=True)
   p=p.transpose(1,2).flatten(2).cpu()
  else:
   w=replay.reshape(len(x),4,3,-1).cuda()
   y=self.net(x,c,patch=lambda i,u:w[:,:,i]);p=None
  self.num+=1;self.pace.tick(self.num)
  return (st[0],st[2],y.argmax(2).cpu()),p
def find(a,db):
 p=a.cuda().reshape(-1,a.shape[-1]);bank=db['key'].cuda()
 h=[]
 for x in p.split(2048):
  d=bank.square().sum(-1)[None]-2*x@bank.T
  h.append(d.argmin(1))
 ix=torch.cat(h).view(len(a),4,1).cpu()
 return ix,db['quick'][ix[:,:,0]]
@torch.inference_mode()
def evaluate(s,name,net):
 f=Path(f'raw/matched_{name}_{s}.npz')
 if f.with_suffix('.json').exists():return json.loads(f.with_suffix('.json').read_text())
 start=states(4096,33471123+s);test=testset(s,4096)
 initial=tuple(torch.from_numpy(test[k])for k in ['identity','prior','current'])
 out={};rows=[]
 for atlas in [-1,0,2]:
  box=Interface(net,s,atlas)
  db=probe(box,start,len(start[0]))
  where=(start[0]==box.q[:,:1]).long().argmax(1)
  stat=dict(model=name,seed=s,reference=atlas,cycle=int(db['cycle']),short=int(db['short']),reverse=int(box.order[db['rev']]==1),switch=int(box.order[db['swap']]==2),location=float((where==db['loc']).float().mean()))
  for runtime in [0,2]:
   ans=initial;ref=initial;score=[];read=[]
   box.blank=runtime
   for t in range(8):
    _,p=box.forward(ans)
    ix,speed=find(p,db)
    patch=pick(p,db,'condition',ix,speed)
    ans,_=box.forward(ans,replay=patch)
    y,act,q=step(ref[1].numpy(),ref[2].numpy(),0)
    read.append((q==speed.numpy()).mean())
    ref=ref[0],ref[2],torch.tensor(y)
    score.append((ref[2]==ans[2]).all(1).numpy())
   a=np.stack(score)
   out[f'r{atlas}_{runtime}']=a
   rows.append({**stat,'runtime':runtime,'read':read[0],'first':a[0].mean(),'whole':a.all(0).mean()})
 print('matched',name,s,[round(float(w['whole']),4)for w in rows],flush=True)
 atomicnp(f,**out);jdump(f.with_suffix('.json'),rows)
 return rows
def run():
 torch.set_float32_matmul_precision('highest')
 rows=[]
 for s in range(4521,4526):
  for name in ['tiedAtt','threeAtt','p_noGate','state','replace','full']:
   a=getnet(name,s,'strongA').cuda()
   m=Tap(a,'block')if name.endswith('Att')else a
   before=digest(m)
   rows.extend(evaluate(s,name,m))
   assert before==digest(m)
   dump('summary/B3_neutral_seed.csv',rows)
   dump('summary/B3_neutral.csv',agg(rows,['model','reference','runtime'],['cycle','short','reverse','switch','location','read','first','whole']))
if __name__=='__main__':run()

