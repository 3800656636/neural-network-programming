from localstate import *
def delay(m,h,p,v,s,raw,rows):
 n=len(h)
 z=m.read(h);idx=sample_order(n,4651510)[:,0];mask=F.one_hot(idx,4).bool()
 cmds=commands(n,4651521,256)
 kept=m.write(h,cache=z,protect=True)
 start=m.write(kept,torch.where(mask,-z,z),protect=True)
 original=m.read(kept)>0
 for method in ['old','calibrated']:
  x=start.clone();y=v.clone()
  mx=torch.zeros(n);mse=torch.zeros(n)
  for j,cmd in enumerate(cmds,1):
   x=m.turn(x,cmd,method=='old');y=rot(y,cmd)
   er=velerr(m.vel(x),y)
   mx=torch.maximum(er,mx);mse+=er.square()
   if j in (1,2,4,8,16,32,64,128,256):
    read=m.read(x)>0
    keep=(~mask|((~original)==read)).all(1)
    side=(mask|(original==read)).all(1)
    restored=(m.load(x)-z).abs().amax(1)<=.01
    yy=x;vv=y;total=mx.clone();choices=torch.ones(n,dtype=torch.bool)
    for a in sample_order(n,4651551).T:
     d=m.read(yy).gather(1,a[:,None])[:,0]>0
     t=(p.gather(1,a[:,None])[:,0]>0)^(idx==a)
     choices&=d==t
     yy=m.turn(yy,(1-a//2)*4+2-d.long(),method=='old')
     vv=rot(vv,(1-a//2)*4+2-t.long())
     total=torch.maximum(total,velerr(m.vel(yy),vv))
    full=choices&(total<=.10)
    raw[f'{s}_{method}_{j}']=torch.stack([er,mx,keep,side,restored,choices,total,(mse/j).sqrt()],1)
    rows.append(dict(seed=s,method=method,length=j,last=(er<=.1).float().mean().item(),roll=(mx<=.1).float().mean().item(),first=int(keep.sum())/n,other=int(side.sum())/n,backup=int(restored.sum())/n,choices=float(choices.float().mean()),allpass=float(full.float().mean()),strict=float((choices&(total<=.05)).float().mean()),rms=float((mse.mean()/j).sqrt())))
def algebra(m,h,p,v,s,trace,rows):
 n=len(h);op=commands(n,4651554,1)[0];inv=op+torch.where((op%2).bool(),1,-1);oth=torch.where(op<4,op+4,op-4)
 idx=sample_order(n,4651556);one=F.one_hot(idx[:,0],4).float();two=F.one_hot(idx[:,1],4).float()
 def check(meth,name,a,b,ref,noncomm=False):
  dz=(m.read(a)-m.read(b)).abs().amax(1);dh=(a-b).norm(dim=1)
  de=velerr(m.vel(a),m.vel(b));motion=(velerr(m.vel(a),ref)<=.10)&(velerr(m.vel(b),ref)<=.10)
  good=(dz>.2 if noncomm else dz<=.001)&(de<=.001)
  if noncomm:good&=((m.read(a)>0)!=(m.read(b)>0)).any(1)
  raw=torch.stack([dz,dh,de,motion,good],1)
  trace[f'{s}_{meth}_{name}']=raw
  rows.append(dict(seed=s,method=meth,relation=name,expected=(good.float().mean().item()),relativeVelocityP95=float(de.quantile(.95)),latentNormP95=float(dh.quantile(.95)),conditionP95=float(dz.quantile(.95)),physical=float(motion.float().mean()),both=float((motion&good).float().mean())))
 for meth in ['old','calibrated']:
  old=meth=='old'
  def turn(x,a):return m.turn(x,a,old)
  idle=h+h@m.old[0] if old else h+h@m.M[0]
  check(meth,'identity',idle,h,v)
  check(meth,'inverse',turn(turn(h,op),inv),h,v)
  check(meth,'commute_two_objects',turn(turn(h,op),oth),turn(turn(h,oth),op),rot(rot(v,op),oth))
  check(meth,'four_turns',turn(turn(turn(turn(h,op),op),op),op),h,v)
  # measure a longer random word followed by its reverse inverse
  a=h;word=commands(n,441998,16)
  for j in word:a=turn(a,j)
  for j in word.flip(0):a=turn(a,j+torch.where(j%2==1,1,-1))
  check(meth,'word_inverse',a,h,v)
 for meth in ['direct','protected']:
  def assign(x,which,val):
   z=m.read(x);return m.write(x,torch.where(which.bool(),torch.full_like(z,val),z),protect=meth=='protected')
  def add(x,which,val):
   return m.write(x,m.read(x)+val*which,protect=meth=='protected')
  a=assign(h,one,.6)
  check(meth,'idempotent',assign(a,one,.6),a,v)
  check(meth,'commute_diff',assign(a,two,-.6),assign(assign(h,two,-.6),one,.6),v)
  check(meth,'sensitive_same',assign(a,one,-.6),assign(assign(h,one,-.6),one,.6),v,True)
  check(meth,'cancel_add',add(add(h,one,.4),one,-.4),h,v)
def main():
 r4=[];r5=[];t4={};t5={}
 for s in S:
  m=Frozen(s);h,p,v=testset('algebra',s)
  delay(m,h,p,v,s,t4,r4);algebra(m,h,p,v,s,t5,r5)
 for name,rows,tr in [('D4',r4,t4),('D5',r5,t5)]:
  dump('summary/'+name+'_seed.csv',rows);atomicnp('raw/'+name+'.npz',**tr)
  g=grouped(rows,list(rows[0])[1:3],list(rows[0])[3:])
  dump('summary/'+name+'.csv',g)
if __name__=='__main__':main()

