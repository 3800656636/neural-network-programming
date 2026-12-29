from d2phys import *
def quant(x,bits):
 if bits==32:return x
 if bits==1:return x.sign()*x.abs().mean(1,keepdim=True)
 mx=x.abs().amax(1,keepdim=True).clamp_min(1.e-8)
 n=2**(bits-1)-1
 return (x*n/mx).round()*(mx/n)
def score3():
 rows=[];raw={}
 for s in S:
  m,x,p,v,z,_,order,turns=data('sweep',s)
  supports=np.load(f'models/d2support{s}.npz')
  shuffle=sample_order(len(z),4488888)
  for ng in [1,2,4]:
   mask=torch.zeros_like(z,dtype=torch.bool).scatter_(1,shuffle[:,:ng],True)
   wanted=(p>0)^mask
   delta=mask.float()*(-2*z)
   def trial(axis,setting,method,y,post=False,pre=None,applied=1):
    r=evaluate(m,x,y,z,wanted,(v if not post else pre[0]),mask,order,turns if not post else None)
    if post:r[:,0]=torch.maximum(r[:,0],pre[1])
    precise=(m.read(y)-(z+delta)).abs().amax(1)
    hit=(r[:,0]<=.1)&(r[:,7]>0)&(r[:,8]<=.01)&(r[:,4]<=.01)&(precise<=.01)
    rows.append(dict(seed=s,axis=axis,setting=setting,method=method,coverage=ng,writes=applied,
       fullValue=float(hit.float().mean()),setValue=float((precise<=.01).float().mean()),**report(r)))
    raw[f'{s}_{ng}_{axis}_{method}_{setting}']=torch.column_stack([r,precise])
   for method in ['protected','direct','sparse11','sparse16']:
    for alpha in [0,.1,.22,.35,.45,.49,.50,.51,.55,.60,.75,.9,1,1.1,1.25,1.5,2,3,4]:
     if method.startswith('sparse'):
      y=x+(delta*alpha)@T(supports[method[6:]])
     else:y=m.write(x,z+delta*alpha,protect=(method=='protected'))
     trial('strength',alpha,method,y)
   for method in ['protected','sparse11','sparse16']:
    d=m.write(x,z+delta,protect=True)-x if method=='protected' else delta@T(supports[method[6:]])
    for bits in [1,2,3,4,6,8,10,12,16,32]:
     trial('precision',bits,method,x+quant(d,bits))
   # Each request aims at the same target z+delta. Compare re-adding a constant and recalculating residual.
   for kind in ['constant','closed']:
    for alpha in [.22,1.]:
     for count in [1,2,4,8,16]:
      y=x;tgt=v;peak=torch.zeros(len(y))
      for i,a in enumerate(turns):
       if i%(16//count)==0:
        u=m.read(y);d=(z+delta-u) if kind=='closed' else delta
        y=m.write(y,u+alpha*d,protect=True)
        peak=torch.maximum(peak,velerr(m.vel(y),tgt))
       y=m.turn(y,a);tgt=rot(tgt,a)
       peak=torch.maximum(peak,velerr(m.vel(y),tgt))
      trial('frequency',count,kind+str(alpha),y,True,(tgt,peak),count)
   print('D3',s,ng,flush=True)
 dump('summary/D3_seed.csv',rows);atomicnp('raw/D3.npz',**raw)
 g=grouped(rows,['axis','setting','method','coverage','writes'],list(rows[0])[6:])
 dump('summary/D3.csv',g)
 for r in g:
  if r['coverage']==1 and (r['method']=='protected' or r['axis']=='frequency'):
   print(r['axis'],r['setting'],r['method'],np.round([r[k] for k in ['p','complete','fullValue','strict','velDamage']],5))
if __name__=='__main__':score3()
