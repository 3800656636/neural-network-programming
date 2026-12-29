from pairedroles import *
@torch.inference_mode()
def run():
 feats=np.load('raw/B_auto.npz');rows=[];trace={}
 allpairs=tk(list(itertools.product(range(96),range(5))))
 pool=[(k,s)for s in extra for k in spec]
 nets={key:getnet(*key)for key in pool}
 codes={key:torch.from_numpy(feats[f'{key[0]}_{key[1]}_code'])for key in pool}
 effects={k:signature(nets[k],codes[k])for k in pool}
 raw={k:qc(nets[k],*allpairs.T)for k in pool}
 r=np.random.default_rng(1508177)
 # Use outcomes of one atomic action in a separate laboratory set. Program truth, guard name and address labels are hidden.
 n=384
 tcal=programs(n,552210,1);scal=r.integers(96,size=n)
 outcome=simulate(scal,tcal)[0][0,:,0]
 ix=tk(scal*5+tcal[:,0,0]);ca=tk(tcal[:,0,1]);cb=tk(tcal[:,0,2])
 # Full programs are newly generated, kept separate from model selection.
 N=2048;prog=programs(N,617019,r.integers(2,8,N));st=r.integers(0,96,N);im=emit(tk(st),760159)
 ref,ts=simulate(st,prog);data=(prog,im,st,ref,ts)
 for a,(name,s) in enumerate(pool):
  key=(name,s);f=nets[key];m=load_machine(S[extra.index(s)%3])
  candidates=[raw[key]];keys=[key]
  for donor in pool:
   if donor[1]==s:continue
   rep=torch.cdist(raw[donor],codes[donor]).argmin(1)
   align=(effects[donor][:,None]!=effects[key][None]).float().sum(-1).argmin(1)
   candidates.append(codes[key][align[rep]]);keys.append(donor)
  val=torch.stack(candidates);count=len(val)
  def score(q,addrs):
   actions=f.choose(cat(q,one(ca[addrs],5),one(cb[addrs],5))).argmax(1)
   future=m['body'].code(tk(scal)[addrs],actions)
   return future==tk(outcome)[addrs]
  ok=score(val[:,ix].flatten(0,1),torch.arange(n).repeat(count)).reshape(count,n)
  # Local baseline can use the same per-event outcomes and all receiver codes. Unseen rows keep the receiver's native response.
  local=raw[key].clone();z=torch.cat([local[ix][None],codes[key][:,None].expand(-1,n,-1)],0)
  good=score(z.flatten(0,1),torch.arange(n).repeat(len(z))).reshape(len(z),n)
  for j in ix.unique():
   mask=(ix==j);choice=good[:,mask].float().sum(1).argmax()
   if choice>0:local[j]=codes[key][choice-1]
  choices={'native':0,'fixed':1,'otherBest':int(ok[1:].float().sum(1).argmax())+1,'local':-1}
  for k in [16,64,384]:
   choices['screen'+str(k)]=int(ok[:,:k].float().sum(1).argmax())
  results={}
  for tag,j in choices.items():
   v=val[j] if j!=-1 else local
   if j not in results:
    tctrl=Table(f,v);rec=evaluate(m,'external',data,s,tctrl)
    results[j]=rec[:,0]<0
   res=results[j];native=results[0]
   row=dict(target=name,seed=s,method=tag,source=keys[j][0] if j!=-1 else '',sourceSeed=keys[j][1]if j!=-1 else '',n=N,complete=res.mean(),gained=(res&~native).mean(),lost=(native&~res).mean(),touched=(res!=native).mean(),replaced=int(j!=0))
   rows.append(row);trace[f'{s}_{name}_{tag}']=res
  print(key,[(a['method'],round(float(a['complete']),4))for a in rows[-len(choices):]],flush=True)
 dump('summary/H2_coach.csv',rows);atomicnp('raw/H2_coach.npz',**trace)
if __name__=='__main__':run()
