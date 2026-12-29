from corridor import *
from tick import load_machine,split,one
def unpack(file):
 with np.load(file) as d:
  step=d['total'];init=d['initial'];records=d['records'];return init,step,records
def measure(out,want,initial):
 init,total,seq=out;tr,nt=want
 n=len(nt)
 ix=total.cumsum()-total
 timelimit=tr.shape[0]
 ref=tr.transpose(1,0,2)[np.arange(timelimit)[None,:]<nt[:,None]]
 tidx=nt.cumsum()-nt
 # Only the portion through first predicted stop is recorded. Require correct length, no timeout.
 done=seq[ix+total-1,4].astype(bool);same=(total==nt)&done
 eq=np.zeros((n,4),bool)
 if same.any():
  rows=seq[np.repeat(same,total),:4]==ref[np.repeat(same,nt),:4]
  eq[same]=np.logical_and.reduceat(rows,(nt[same].cumsum()-nt[same]),axis=0)
 final=seq[ix+total-1,0]==ref[tidx+nt-1,0]
 outcome=eq[:,0]&eq[:,1]&same
 full=eq.all(1)&same&(init==initial)
 scores=dict(complete=full,physical=outcome,act=eq[:,1],pointer=eq[:,2]&eq[:,3],stoptime=same,final=final&done,start=init==initial,timeout=~done)
 return np.column_stack(list(scores.values())).astype('uint8'),{k:v.mean() for k,v in scores.items()}
def external(model,st,tape):
 # Symbolic controller accesses only the discrete sensory code. Check body before treating reference dynamics as exact.
 tup=tk(list(itertools.product(range(96),range(5))))
 pred=model['body'].code(*tup.T)
 assert torch.equal(pred,transit(*tup.T))
 seq,total=simulate(st,tape)
 return st,total,seq.transpose(1,0,2)[np.arange(len(seq))[None,:]<total[:,None]]
def certify(m):
 u=tk(list(itertools.product(range(96),range(5))))
 body=m['body'].code(*u.T);g=m['fact'].guard(cat(statefeat(u[:,0]),one(u[:,1],5))).argmax(1)
 # All valid guard outputs and all pairs of action codes, even held-out combinations.
 q,y,z=tk(list(itertools.product(range(3),range(5),range(5)))).T
 a=m['fact'].choose(cat(one(q,3),one(y,5),one(z,5))).argmax(1)
 act=torch.where(q==2,0,torch.where(q==1,y,z))
 r=tk([(q,wait,n,p,c) for q,wait,n,p in itertools.product(range(3),range(2),range(1,6),range(8)) for c in range(n) if q!=2 or (n==1 and wait==0 and c==0)])
 i,w,k,p,c=r.T
 flow=m['fact'].flow(cat(one(i,3),one(w,2),one(k-1,5),one(p,8),one(c,5)))
 a1,c1,e=split(flow,[8,5,2]);hit=(i==1)|((i==0)&(w==0))
 advance=hit&(k==c+1);pc=(p+advance.long()).clamp_max(7);clock=torch.where(advance,0,c+hit.long())
 valid=(q!=2)|((y==0)&(z==0))
 return dict(validActN=int(valid.sum()),validActErrors=int(((a!=act)&valid).sum()),nonCanonicalStopErrors=int(((a!=act)&~valid).sum()),bodyN=len(body),bodyErrors=int((body!=transit(*u.T)).sum()),guardN=len(g),guardErrors=int((g!=guard(*u.T)).sum()),actionN=len(a),actionErrors=int((a!=act).sum()),flowN=len(p),flowErrors=int(((a1!=pc)|(c1!=clock)|(e!=(i==2))).sum()))
def main():
 p=np.load('data/compiled.npz');answer=np.load('data/d6answer.npz')
 check=[];rows=[];allout={}
 models={s:load_machine(s) for s in S}
 for s,m in models.items():check.append(dict(seed=s,**certify(m)))
 print(check,flush=True);dump('summary/D6_finite.csv',check)
 for k in p.files:
  initial=answer[k];tape=p[k];want=simulate(initial,tape)
  for s in S:
   for mode in ['fact','ext','joint','auto']:
    if mode=='ext':
     f=Path(f'raw/tape_{s}_fact_{k}.npz')
     if not f.is_file():continue
     st=np.load(f)['initial']
     out=external(models[s],st,tape)
    else:
     f=Path(f'raw/tape_{s}_{mode}_{k}.npz')
     if not f.is_file():continue
     out=unpack(f)
    mat,res=measure(out,want,initial)
    allout[f'{s}_{k}_{mode}']=mat
    rows.append(dict(seed=s,task=k,mode=mode,**res,n=len(initial),programs=len(np.unique(tape.reshape(len(tape),-1),axis=0)),maxsteps=want[1].max(),meansteps=want[1].mean()))
   # distinguish an execution error versus a pure perception error on each wrong case
   f=Path(f'raw/tape_{s}_fact_{k}.npz')
   if f.is_file():
    ds=unpack(f);m2,res=measure(ds,simulate(ds[0],tape),ds[0]);allout[f'{s}_{k}_perceived']=m2
 dump('summary/D6_seed.csv',rows)
 ag=[]
 for k in p.files:
  for mode in ['fact','ext','joint','auto']:
   ls=[r for r in rows if r['task']==k and r['mode']==mode]
   if len(ls)!=3:continue
   r=dict(task=k,mode=mode,**{c:np.mean([q[c]for q in ls])for c in list(ls[0])[3:]})
   ag.append(r);print(k,mode,*[round(r[c],4)for c in ['complete','act','start','final','timeout']],int(r['maxsteps']))
 if ag:dump('summary/D6.csv',ag)
 atomicnp('raw/D6_scores.npz',**allout)
if __name__=='__main__':main()


