"""Teach an independently initialized wrist writer from past camera histories alone.
No teacher layers copied. No task names, motor records, poses, or successor frames consumed during fitting.
Validation selects highest agreement of the program-induced direction with the teacher's direction field.
Run evaluation separately. The serving path never loads the teacher.
"""
from wrist_writer import *
from transfer_writer import paired,compare
import itertools
def past(ids):
 # Only the history tensor is stored. The next image is not a training target.
 fields=[]
 for i in ids:
  with np.load(feature_path('wrist',i))as g:Z=torch.as_tensor(g['x'],device='cuda')
  if len(Z)>=4:fields.append(Z[:-1].unfold(0,3,1).movedim(-1,1))
 return torch.cat(fields)
def field(v,n):
 s,t=sparse(v,n)
 z=t.square().mean((1,3),keepdim=True).sqrt().clamp_min(1.e-7)
 return v.new_zeros(v.shape,dtype=torch.float).scatter(1,s[...,None,None].expand_as(t),t/z),s
def step(m,x,teacher,student,strict=True,verify=False):
 with torch.no_grad():
  a=x.new_zeros(len(x),3,4,7);a[:,:,:,6]=.5
  p,h=history(m,x,a,False)
  target=teacher(feat(x,None,False));t,ref=field(target,32 if strict else 144)
  t=t.transpose(1,2)*.025
  features=feat(x,h,True)
 raw=student(features)
 d,s=field(raw,32)
 d=d*.12
 pos,neg=paired(m,x,a,s,d.gather(1,s[...,None,None].expand(-1,-1,3,256)))
 if verify:
  assert torch.isfinite(pos).all() and torch.isfinite(neg).all() and (pos-neg).square().mean()>0
 cosine=F.cosine_similarity((pos-neg).flatten(2),t.flatten(2),dim=2)
 # Auxiliary site salience alignment only with the teacher. It contains no control or image-pair target.
 sa=raw.square().mean((2,3)).clamp_min(1.e-10).log()
 goal=target.square().mean((2,3)).clamp_min(1.e-10).log()
 scale=lambda y:(y-y.mean(1,keepdim=True))/y.std(1,keepdim=True).clamp_min(.001)
 loss=1-cosine.mean()+.055*(scale(sa)-scale(goal)).square().mean()
 return loss,cosine.detach()
@torch.no_grad()
def val(m,teacher,student,V):
 return torch.cat([step(m,x.float(),teacher,student,True)[1]for x in V.split(10)]).mean().item()
def fit():
 torch.manual_seed(572)
 m=real_model();teacher=reader(m,False)
 h0=digest(m);h1=digest(teacher)
 net=Directions(256).cuda();nsteps=2400
 X=past(range(60));V=past(range(60,70))[::4]
 print('camera-only histories',X.shape,V.shape,flush=True)
 step(m,X[:2].float(),teacher,net,strict=True,verify=True)
 opt=torch.optim.AdamW(net.parameters(),lr=.0016,fused=True,weight_decay=.015)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0016,total_steps=nsteps,pct_start=.12)
 logs=[];best=-1;t=time.time()
 for j in range(nsteps):
  x=X[torch.randint(len(X),(10,),device='cuda')].float()
  loss,cos=step(m,x,teacher,net,strict=j>=500)
  opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.0)
  opt.step();sch.step()
  if (j+1)%200==0:
   sim=val(m,teacher,net,V);row=dict(step=j+1,agreement=sim,seconds=time.time()-t)
   print(row,flush=True);logs.append(row)
   if sim>best:
    best=sim;torch.save(dict(source=h1,sha=h0,step=j+1,params=sum(p.numel()for p in net.parameters()),net=net.state_dict()),M/'wrist_student.pt')
 assert digest(m)==h0 and digest(teacher)==h1
 dump(R/'distill_log.json',logs)
def load_student(m):
 w=torch.load(M/'wrist_student.pt',map_location='cuda',weights_only=True)
 assert digest(m)==w['sha']
 s=Directions(256).cuda().eval().requires_grad_(False);s.load_state_dict(w['net'])
 return s
@torch.inference_mode()
def test():
 assert 'fit'not in sys.argv
 m=real_model();s=load_student(m);h=digest(m);h1=digest(s)
 out=[]
 for i,j,x,y,a in batches(range(80,100)):
  p,h0=history(m,x,a,False)
  site,d=sparse(s(feat(x,h0,True)),32)
  d=d*.12/d.square().mean((1,3),keepdim=True).sqrt().clamp_min(1.e-7)
  col=[]
  for shift in [0,53]:
   where=(site+shift)%144
   pos,neg=paired(m,x,a,where,d)
   col+=list(compare(pos,neg,x,y))
   # All 12 new signed two-port combinations executed before scoring against the observed outcome.
   vals=[]
   for r,t in itertools.combinations(range(3),2):
    for u,v in itertools.product((-1,1),repeat=2):
     q=apply(m,x,a,where,(d[:,:,r]*u+d[:,:,t]*v)*.7)
     vals.append(diff(q,y))
   col.append(torch.stack(vals,1))
  row=torch.cat(col,1).cpu().numpy()
  out.append(np.c_[np.full(len(x),i),np.arange(j,j+len(x)),row])
  if not j:print('independent',i,flush=True)
 rows=np.vstack(out)
 assert rows.shape==(2105,38)and digest(m)==h and digest(s)==h1
 np.save(R/'student_pred.npy',rows)
if __name__=='__main__':
 if 'fit'in sys.argv:fit()
 elif 'serve'in sys.argv:test()
