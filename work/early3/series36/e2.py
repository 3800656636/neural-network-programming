from tick import *
from corridor import *
from d6score import load_machine
@torch.inference_mode()
def path(mod,code,table,gold,length,mode):
 # Every intervention acts only on the first true contact, except early_fire.
 n=len(code);body=mod['body'];ctr=mod['fact'];s=code
 p=torch.zeros(n,dtype=torch.long);c=p.clone();done=p.bool();fired=done.clone()
 matched=~done;states=~done;counter=~done;acts=~done
 at=torch.full_like(s,-1);end=at.clone();ix=torch.arange(n);gold=torch.from_numpy(gold)
 goodstate=matched.clone();goodpc=matched.clone();goodaction=matched.clone()
 for i in range(len(gold)+28):
  t=table[ix,p]
  q=ctr.guard(cat(obsfeat(s),one(t[:,0],5))).argmax(1)
  hit=(~fired)&(~done)&(t[:,0]==1)&(q==int(mode!='early_fire'))
  if hit.any():
   # Contrasting natural latent from a real state with the same speed. Moving the ball to the centre destroys contact.
   donor=torch.where(s%4<2,s%4,92+s%4) if mode=='early_fire' else (s%4+44)
   if mode=='donor_true':donor=(23-s//4)*4+(s%4+2)%4
   bad=ctr.guard(cat(obsfeat(donor),one(t[:,0],5))).argmax(1)
   if mode not in ['clean','early_fire','donor_true']:assert (bad[hit]==0).all()
   if mode=='donor_true':assert (bad[hit]==1).all()
   at[hit]=i
  else:bad=q
  failed=torch.where(hit,bad,q)
  def heads(q0):
   qq=one(q0,3)
   a=ctr.choose(cat(qq,one(t[:,1],5),one(t[:,2],5))).argmax(1)
   f=ctr.flow(cat(qq,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)))
   r,k,d=split(f,[8,5,2]);return a,r,k,d
  a,p2,c2,stop=heads(failed)
  if mode in ['clean','action_only','flow_only','repair_guard','repair_state']:
   act,ptr,ct,st=heads(q)
   if mode in ['clean','action_only','repair_guard']:a=act
   if mode in ['clean','flow_only','repair_guard']:p2,c2,stop=ptr,ct,st
  x=body.code(s,a)
  if mode=='repair_state':
   x=body.code(s,act);p2,c2,stop=ptr,ct,st
  fired|=hit
  end[(~done)&(stop==1)]=i+1
  s=torch.where(done,s,x);p=torch.where(done,p,p2);c=torch.where(done,c,c2)
  if i<len(gold):
   g=gold[i]
   aa=g[:,1]==a;ss=s==g[:,0];cc=(p==g[:,2])&(c==g[:,3])
   live=(i<length)
   goodstate[hit]=ss[hit];goodpc[hit]=cc[hit];goodaction[hit]=aa[hit]
   states=states&(~live|ss);counter=counter&(~live|cc);acts=acts&(~live|aa)
  done|=stop.bool()
  if done.all():break
 final=gold[length-1,ix,0]
 same=end==length
 return torch.stack([fired,goodaction,goodstate,goodpc,same,(s==final)&done,states&counter&acts&same],1).numpy()
def calc():
 initial=tk(np.tile(np.arange(96),5))
 tape0=np.stack([tape([(1,2,1,1,k),(2,3,0,0,1),(0,1,0,0,3)])for k in range(1,6)for _ in range(96)])
 g,l=simulate(initial.numpy(),tape0)
 names=['intervened','same_action','same_state','same_flow','exact_stop','final','full']
 rows=[];d={}
 for s in S:
  mod=load_machine(s)
  for mode in ['clean','block_guard','action_only','flow_only','repair_state','repair_guard','donor_true','early_fire']:
   t=path(mod,initial,tk(tape0),g,tk(l),mode)
   d[str(s)+'_'+mode]=t
   rows.append(dict(seed=s,mode=mode,n=len(t),**dict(zip(names,t.mean(0)))))
   if s==S[0]:print(mode,t.mean(0).round(3),flush=True)
 dump('summary/E2.csv',rows);atomicnp('raw/E2.npz',**d)
if __name__=='__main__':calc()

