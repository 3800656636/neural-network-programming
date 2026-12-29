from machine32 import *
import sys
OPS=['READ','WRITE','ADD','MASK','REPLACE','STORE','RECALL','RESET']
def err(x,v):return (x-v).reshape(-1,2,2).norm(dim=-1).amax(1)
def make(n,seed):
 p,v=sample(n,seed)
 donor,dv=sample(n,seed+1)
 g=rng(seed+2)
 def u(*sh):return torch.rand(*sh,device=dev,generator=g)
 a=(u(n,4).argsort(1)) # address permutation, first is selected
 literal=torch.where(u(n,4)>.5,.6,-.6)
 step=torch.where(u(n,4)>.5,.4,-.4)
 scratch=torch.where(u(n,4)>.5,.6,-.6)
 ball=(u(16,n)>.5).long();pos=u(16,n)>.5
 order=u(n,4).argsort(1)
 return dict(p=p,v=v,donor=donor,dv=dv,idx=a[:,0],literal=literal,inc=step,scratch=scratch,ball=ball,pos=pos,order=order)
def setup(q):
 p=q['p']/.8;sel=F.one_hot(q['idx'],4).bool()
 def set1(y):return torch.where(sel,y,p)
 wanted=dict(READ=p,WRITE=set1(q['literal']),ADD=set1(p+q['inc']),MASK=set1(torch.zeros_like(p)),REPLACE=set1(q['donor']/.8),STORE=p,RECALL=torch.where(sel,p,q['scratch']),RESET=p)
 r=q['v'];traj=[]
 for ball,pos in zip(q['ball'],q['pos']):r=rotate(r,ball,pos);traj.append(r)
 return sel,wanted,torch.stack(traj)
def query_truth(q,kind,wanted,sel,traj):
 r=traj[-1];ys=[];ds=[]
 for idx in q['order'].T:
  addr=idx[:,None]
  truth=wanted[kind].gather(1,addr)[:,0]>0
  skip=(idx==q['idx'])&(kind=='MASK')
  r=torch.where(skip[:,None],r,rotate(r,1-idx//2,truth))
  ys.append(r);ds.append(torch.where(skip,0,torch.where(truth,1,-1)))
 return torch.stack(ys),torch.stack(ds)
def run_one(machine,q,im,dm,methods,delay=16):
 m=machine;b=m.b
 h=b(im);z=m.read(h);zd=m.read(b(dm))
 n=len(h)
 sel,wanted,traj=setup(q)
 truth={k:query_truth(q,k,wanted,sel,traj) for k in OPS}
 result={}
 alt={'WRITE':q['literal'],'ADD':z+q['inc'],'REPLACE':zd,'MASK':torch.zeros_like(z)}
 rawbase=b.read(h)
 result['z']=z;result['base']=rawbase
 for mode in methods:
  old=mode=='legacy'
  protect=mode not in ['direct','legacy','omit']
  def write(h,z=None,cache=None):return m.write(h,z,cache,protect)
  def turn(h,act):return m.turn(h,act,old)
  def delayrun(x):
   maxerr=torch.zeros(n,device=dev)
   for ball,pos,y in zip(q['ball'],q['pos'],traj):
    x=turn(x,op(ball,pos));maxerr=torch.maximum(maxerr,err(b.read(x),y))
   return x,maxerr
  kept=h if mode in ['external','empty','omit'] else write(h,cache=z)
  overwritten=write(kept,q['scratch'])
  late,me=delayrun(overwritten)
  backup=z if mode=='external' else m.load(late)
  if mode=='wrong':backup=backup.roll(1,1)
  # Controls use the same requested operation, with the intervention withdrawn.
  for kind in OPS:
   if mode in ['empty','wrong','external'] and kind not in ['STORE','RECALL','RESET']:continue
   before=h;target=z
   if kind in ['RECALL','RESET']:
    before=late
    target=torch.where(sel,z,q['scratch']) if kind=='RECALL' else z
    restore=torch.where(sel,backup,m.read(late)) if kind=='RECALL' else backup
    applied=late if mode=='omit' else write(late,restore)
    x=applied
    maxerr=torch.maximum(me,torch.maximum(err(b.read(kept),q['v']),err(b.read(overwritten),q['v'])))
    same=~sel if kind=='RECALL' else torch.zeros_like(sel)
    sloterr=(backup-z).abs().amax(1)
    current=traj[-1]
   else:
    if kind in alt:target=torch.where(sel,alt[kind],z)
    if kind=='STORE':applied=kept
    elif kind=='READ' or mode=='omit':applied=h
    else:applied=write(h,target)
    x,maxerr=delayrun(applied)
    same=torch.ones_like(sel) if kind in ['READ','STORE'] else ~sel
    sloterr=(m.load(x)-z).abs().amax(1) if kind=='STORE' and mode!='external' else torch.zeros(n,device=dev)
    current=q['v']
   new=m.read(x)
   before_z=m.read(before)
   observed=b.read(applied)
   delta=err(observed,b.read(before))
   maxerr=torch.maximum(maxerr,err(observed,current))
   # Compare to the internal specification and, separately, the independent simulator's answer.
   num=(new-target).abs().amax(1)
   off=torch.where(same,(new-before_z).abs(),0.).amax(1)
   side=(((new>0)!=(before_z>0))&same).any(1)
   ys,ds=truth[kind];decisions=[];errs=[]
   memo=m.load(x)
   for idx,yy in zip(q['order'].T,ys):
    val=m.read(x).gather(1,idx[:,None])[:,0]
    # The same threshold applies to every instruction, with no MASK flag at test time.
    skip=val.abs()<1.e-4
    direction=val>0
    decisions.append(torch.where(skip,0,torch.where(direction,1,-1)))
    x=torch.where(skip[:,None],x,turn(x,op(1-idx//2,direction)))
    errs.append(err(b.read(x),yy))
   queryerr=torch.stack(errs).amax(0)
   got=torch.stack(decisions)
   ok=(got==ds)
   hit=ok.T.gather(1,q['order'].argsort(1).gather(1,q['idx'][:,None]))[:,0] if kind!='RESET' else ok.all(0)
   srcval=(z if mode=='external' else memo) if kind=='STORE' else backup
   savederr=(srcval-z).abs().amax(1)
   result['state_'+mode+'_'+kind]=new
   out=torch.stack([num,off,side.float(),sloterr,delta,maxerr,queryerr,hit.float(),ok.all(0).float(),savederr],1)
   result[mode+'_'+kind]=out
   result['decision_'+mode+'_'+kind]=got.T.to(torch.int8)
 return result
@torch.inference_mode()
def main(tag,n,seed):
 methods=['direct','protected','legacy','external','empty','wrong','omit']
 q=make(n,seed);im=images(q['p'],q['v']);dm=images(q['donor'],q['dv'])
 allout={k:x.cpu().numpy() for k,x in q.items()}
 for s in seeds:
  m=Interface(s);t=time.time()
  r=run_one(m,q,im,dm,methods)
  for k,x in r.items():allout[str(s)+'_'+k]=x.cpu().numpy()
  for k in OPS:
   a=r['protected_'+k];print(k,[(v.float().mean()*100).item() for v in [a[:,0]<=.01,a[:,3]<=.01,a[:,5:7].amax(1)<=.1,a[:,8]>0]],flush=True)
  print(s,round(time.time()-t,2),flush=True)
 np.savez_compressed(tag+'.npz',**allout)
if __name__=='__main__':
 if len(sys.argv)==1:main('pilot',1024,320167)
 else:main(*[sys.argv[1],int(sys.argv[2]),int(sys.argv[3])])


